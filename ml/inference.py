'''
Turns an image into a finding, a confidence, a mask, and a heatmap
This is whats going to be used by our HTTP service and eval

Confidence is the modeks confidence from the finding it reports with:
- polyp detected -> avg polyp probability inside the prediced mask (min 0.5)
- no polyp detected -> 1 minus the highest polyp probability anywhere in the image.
    Any weak speck that is too small to count as a detection is given a low confidence which is "no polyp"
    these will be flagged in the portal for closer review
'''
from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from explain import DEFAULT_CAM_LAYER, GradCAM
from datasets import IMAGENET_MEAN, IMAGENET_STD
from model import ResNetUNet, load_checkpoint

'''
probability: the models own polyp probability at each pixel (what the mask is cut from and shows where it is unsure)
gradcam: gradcam from cam_layer, see explain.py for more
'''
HEATMAP_METHODS = ("probability", "gradcam")
# refuse any dummy large images
MAX_PIXELS = 40000000

# takes the models predicted probabilites and decides whether a polyp was detected, how confident the pred was, and how much of the image is affected
def decide_finding(probs: torch.Tensor, threshold: float, min_area_frac: float):
    # creates a binary mask for every pixel against the threshold so >= is true otherwise is false
    mask = probs >= threshold
    # calculates what fraction of the image was classified as a polyp. float() converts true and false to 1.0 0.0, mean is avg, item() converts to reg python num
    area_frac = mask.float().mean().item()
    # decides if a polyp was predicted, having a min_area prevents tiny insignificant predictions from being reported as a detection
    detected = area_frac >= min_area_frac
    # conditional expression to calculate confidence, see top comment for the calculation 
    confidence = probs[mask].mean().item() if detected else 1.0 - probs.max().item()
    # min max thing just keeps confidence between 0 nd 1
    return mask, bool(detected), float(min(max(confidence, 0.0), 1.0)), area_frac

@dataclass
class Prediction:
    detected: bool
    confidence: float
    mask: np.ndarray # (H, W) bool at the original image size
    probs: np.ndarray # (H, W) float32 polyp probability at the original image size
    heatmap: np.ndarray | None # (H, W) float32 in [0, 1] computed only when polyp is detected
    details: dict = field(default_factory=dict) # default_factory createes a new empty dict whenever a new instance is made

class Predictor:
    # * just means you need to provide all arguments after the * using their names i.e. version=""
    def __init__(self, model: ResNetUNet, img_size: int, *, version: str, is_demo: bool = False, device: str | torch.device = "cpu", temperature: float = 1.0, min_area_frac: float = 0.001, threshold: float = 0.5, mean=IMAGENET_MEAN, std=IMAGENET_STD, meta: dict | None = None, cam_layer: str = DEFAULT_CAM_LAYER, heatmap_method: str = "probability"):
        if heatmap_method not in HEATMAP_METHODS:
            raise ValueError(f"heatmap_method must be one of {HEATMAP_METHODS}")
        self.heatmap_method = heatmap_method
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.model = model.to(device).eval()
        self.img_size, self.version, self.is_demo = img_size, version, is_demo
        self.device = torch.device(device)
        self.temperature, self.min_area_frac, self.threshold = float(temperature), float(min_area_frac), float(threshold)
        self.mean, self.std = tuple(mean), tuple(std)
        self.cam_layer = cam_layer
        self.meta = meta or {}

    # classmethod just means the method belongs to this class, its just something you need to do, so when you see cls it means this class (Predictor)
    @classmethod
    # loads the existing model from a checkpoint and just as a reminder for myself **kw just means that extra keyword args can be passed
    def from_checkpoint(cls, path: str | Path, device: str = "cpu", temperature: float | None = None, **kw) -> "Predictor":
        path = Path(path)
        model, meta = load_checkpoint(path, device)
        if temperature is None:
            cal = path.parent / "calibration.json"
            temperature = float(json.loads(cal.read_text())["temperature"]) if cal.exists() else 1.0
        # this builds a models version name using the checkpoint metadata
        version = f"unet-{meta['encoder']}-{'+'.join(meta.get('train_on', ['unknown']))}-ep{meta.get('epoch', '?')}"
        norm = meta.get("normalization", {})
        # creates and returns our predictor 
        return cls(model, meta["img_size"], version=version, device=device, temperature=temperature, mean=norm.get("mean", IMAGENET_MEAN), std=norm.get("std", IMAGENET_STD), meta=meta, **kw)

    @classmethod
    # this will hopefully become useless quick, its just random weights and the output doesnt matter, im just using this to check the portal wiring before I train a model. If this is here later either I hate myself or I just forgot about it
    def untrained_demo(cls, img_size: int = 352, encoder: str = "resnet18", seed: int = 0, **kw) -> "Predictor":
        torch.manual_seed(seed)
        model = ResNetUNet(encoder, pretrained=False) 
        return cls(model, img_size, version="untrained-random-demo", is_demo=True, **kw)

    # our preprocessing functio to our images can be processed by our model
    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        # makes sure the image is RGB and resizes it to match the correct image size, BILINEAR blends nearby pixels so the result of the resize is smoother
        image = image.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        # converts our image to a tensor, normalizes it, and adds a batch dimension with the unsqueeze part
        return TF.normalize(TF.to_tensor(image), self.mean, self.std).unsqueeze(0).to(self.device)

    # runs an image through the trained model, determines if a polyp was dected, optionally makes a heatmap, and packages it into a prediction 
    def predict(self, image: Image.Image, with_heatmap: bool = True) -> Prediction:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image is too large")
        start = time.perf_counter()
        w, h = image.size
        x = self._preprocess(image)

        use_cam = with_heatmap and self.heatmap_method == "gradcam"
        with (GradCAM(self.model, self.cam_layer) if use_cam else contextlib.nullcontext()) as cam:
            if use_cam:
                logits = cam.forward(x)
            else:
                with torch.no_grad():
                    logits = self.model(x)
            # converts logits into probabilites 
            probs_small = torch.sigmoid(logits.detach() / self.temperature)
            # resizes predictions to the original image dimensions 
            probs = F.interpolate(probs_small, size=(h, w), mode="bilinear", align_corners=False)[0, 0]

            mask, detected, confidence, area_frac = decide_finding(probs, self.threshold, self.min_area_frac)

            heat = None
            if detected and with_heatmap:
                if use_cam:
                    # makes the numerical heatmap
                    small = cam.heatmap(logits)
                    # resizes the heatmap to orignial image dimensionsm the [None, None] adds batch and channel dimensions so interpolation can process it
                    heat = F.interpolate(small[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                else:
                    heat = probs
                # moves heatmap to cpu and converts into a numpy array
                heat = heat.clamp(0, 1).cpu().numpy().astype(np.float32)
                # a blank map says nothing so just dont show it
                if heat.max() <= 0:
                    heat = None

        details = {
            "max_prob": round(probs.max().item(), 4),
            "area_fraction": round(area_frac, 5),
            "temperature": self.temperature,
            "processing_ms": round((time.perf_counter() - start) * 1000),
        }
        return Prediction(detected=detected, confidence=confidence, mask=mask.cpu().numpy(), probs=probs.cpu().numpy().astype(np.float32), heatmap=heat, details=details)

# Turns our mask into a image that highlights the predicted polyp spot
def mask_to_rgba(mask: np.ndarray) -> Image.Image:
    # just creates an empty RGBA image, A is transparency idk why. *mask.shape just unpacks the mask dimensions
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    # for every pixel where the mask is True, we have Red: 0, Green: 220, Blue: 255, A: 255 which creates a bright cyan overlay wherever the model predicts a polyp
    rgba[mask] = (0, 220, 255, 255)
    # converts our numpy array to a PIL image that we use 
    return Image.fromarray(rgba, "RGBA")

# Creates a colored gradcam heatmap. From low to high heatmap value it goes, black, dark red, orange, yellow, white
def heatmap_to_rgba(heat: np.ndarray) -> Image.Image:
    # keeps each heatmap value between 0 and 1
    c = np.clip(heat, 0, 1)
    # same as other function, makes a empty rgba image
    rgba = np.zeros((*heat.shape, 4), dtype=np.uint8)
    # THIS PART SUCKS OH MY GOD PLEASE LET ME BE FREE PLEASE PLEASE PLEASE FREE ME FROM THIS TORMENT
    rgba[..., 0] = np.clip(c * 3, 0, 1) * 255 # controls how much red appears based on heatmap intensity 
    rgba[..., 1] = np.clip(c * 3 - 1, 0, 1) * 255 # green channel
    rgba[..., 2] = np.clip(c * 3 - 2, 0, 1) * 255 # blue channel
    rgba[..., 3] = c * 255  # sets transparency, low heatmap values are more transparent, high are more opaque. Important cuz we wanna see the og image underneath the heatmap
    return Image.fromarray(rgba, "RGBA")  