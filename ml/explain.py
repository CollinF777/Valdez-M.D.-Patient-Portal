'''
This is the gradcam file
Gradcams just show what parts of the image is meant to have pushed the model towards saying something is a polyp
The models last encoder stage is weighted by how much each of its channels raised the polyp score inside the region
of interest, then upsampled to the image
The heatmap can be used in the portal to show doctors supporting evidence although it shouldnt be treated as 100% proof
'''
from __future__ import annotations

import torch
import torch.nn.functional as F

'''
U-Net skip connections let the output bypass the deepest layers, so Grad-CAM taken there i.e. layer4 comes out blank or meaningless.
The default is up1 which is the last decoded block (half resolution) since that layer feeds yje output directly.
Since its so close to the output, the heatmaps resembles the models own mask, so high overlap with the polyp mostly just restates the 
segmentation quality 
The deletion / insertion and weight-randomization checks in explain_eval.py are the informative layers 
'''
DEFAULT_CAM_LAYER = "up1"

# our main GradCAM class that we can reuse later on, this isnt the visual tho, just the numerical map
class GradCAM:
    '''
    Okay so obviously this is jsut the constructor so Im just going to quickly write what each param is before my ass forgets
    model - the trained PyTorch model we want to explain
    layer_name - Identifies which model layer the Grad-CAM should examine
    Then the two extra private variables inside 
    self._handle - stores a ref to a forward hook so it can be removed later. A forward hook is a tiny function that attaches to a model layer
        so it can observe what happens when that layer runs. We need this since the GradCAM only needs to capture the layers activations when making
        the heatmap, not all the time so we shouldnt keep capturing outside of the heatmap
    self._act - will store the activations produced by the selected layer. activations are feature values produced by the neural network
        for ours, its the feature map produced by the final ResNet encoded stage aka layer4
    '''
    def __init__(self, model: torch.nn.Module, layer_name: str = DEFAULT_CAM_LAYER):
        self.model = model
        self.layer = getattr(model, layer_name)
        self._handle = None
        self._acts = None

    # automatic function that runs when you start with a with statement. Its job is just to attach the forward hook so we can capture the models activations
    def __enter__(self):
        '''
        Oh man a lambda function, Matt would be so happy
        Okay so register_forward_hook is a function that runs whenever a particular layer performs its forward pass
        Now moving on to the lamba function inside of it
        The hook is getting three arguments, anythignw with a _ means the those arguments arent neeeded
        _m - is the module layer being executed 
        _i - the inputs passed into that layer 
        out - the output produced by that layer
        Basically, everytime layer4 runs, the output gets saved in _acts
        '''
        self._handle = self.layer.register_forward_hook(lambda _m, _i, out: setattr(self, "_acts", out))
        return self

    # runs whenever a with block finishes, need it so the hook doesnt stay attached
    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._acts = None

    # normal forward pass but with gradients enabled so a heatmap can be computed after
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        # guarnatees a graph even if the encoder is frozen
        x = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            return self.model(x)

    # the reason why we even have this file, this generates our heatmap
    def heatmap(self, logits: torch.Tensor, region: torch.Tensor | None = None) -> torch.Tensor:
        # we need to call forward first cuz otherwise we wont have outputs to use
        if self._acts is None:
            raise RuntimeError("Call forward() first")
        # if a region isnt selected to explain then we create one with the models predictions
        if region is None:
            # creates a boolean mask
            region = logits.detach() > 0
        # converts our mask to the same numeric data type as logits
        region = region.to(logits.dtype)
        # if the model doesnt predict any foreground (polyp) pixels, the gradcam will explain the overall output instead of just having an empty region
        if region.sum() == 0:
            # replaces the region with ones
            region = torch.ones_like(region)

        score = (logits * region).sum()
        # measures how important each feature map is to the selected prediction
        grads = torch.autograd.grad(score, self._acts, retain_graph=True)[0]
        # caclulates feature importance weights, tells the gradcam how much importance to give each feature map
        weights = grads.mean(dim=(2, 3), keepdim=True)
        '''
        This is where we start putting the actual heatmap together and I hate it
        weights * self._acts multiplies each feature map by its importance weight
        .sum(dim=1, keepdim=True) combines all the feature maps into one
        F.relu removes all negative values
        .detatch disconnects the resulting heatmap from the computation graph
        '''
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True)).detach()
        # resizes the heatmap to match the output dimensions since the encoders feature maps are smaller than the original input image
        cam = F.interpolate(cam, size=logits.shape[-2:], mode="bilinear", align_corners=False)[0, 0]

        # all the stuff below just normalizes the heatmap
        cam = cam - cam.min()
        peak = cam.max()
        return cam / peak if peak > 0 else torch.zeros_like(cam)

'''
Calculates how much each pixel in the original img contributes to the models segmentation prediction
x is our input image tensor
region is the optional area of the output to explain
steps is the number of points sampled along the path from baseline to input
chunk is the number of those points processed together
'''
def ig_attribution(model: torch.nn.Module, x: torch.Tensor, region: torch.Tensor | None = None, steps: int = 16, chunk: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
    if region is None:
        region = logits > 0
    region = region.to(x.dtype)
    if region.sum() == 0:
        region = torch.ones_like(region)

    # the baseline image is one with all pixel values set to 0, the algo will gradually move from this baseline to the actual input img
    baseline = torch.zeros_like(x)
    # generates a sequence of evenly spaced values from 1/steps through 1.0
    alphas = torch.arrange(1, steps + 1, dtype=x.dtype, device=x.device) / steps
    # creates a tensor matching the inputs img dimensions filled with zeros, will accumulate the gradients collect at each interpolation point
    total = torch.zeros_like(x)
    for start in range(0, steps, chunk):
        # process interpolation points, the view part reshapes the alpha values so the can brodcast across the img tensor
        a = alphas[start:start + chunk].view(-1, 1, 1, 1)
        # where the interpolation happens, calculates intermediate imgs between baseline and og img
        path = (baseline + a * (x - baseline)).requires_grad_(True)
        with torch.enable_grad():
            score = (model(path) * region).sum()
            # calculates gradient of score with respect to the input imgs, aka measures how much the selected output changes if individual input px vals changed
            grads = torch.autograd.grad(score, path)[0]
        total += grads.sum(dim=0, keepdim=True)
    # this is the actual integrated gradients calculation, big scary formula might be in paper idk
    return (x - baseline) * total / steps, logits, region

# takes raw px attribution scores and converts them into a normalized heatmap
def integrated_gradients(model: torch.nn.Module, x: torch.Tensor, region: torch.Tensor | None = None, steps: int = 16, chunk: int = 4, smooth: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    attribution, logits, _ = ig_attribution(model, x, region, steps, chunk)
    # relu bc we want to only visualize positive contributions
    heat = F.relu(attribution.sum(dim=1, keepdim=True))
    # smoothing makes the heatmap less noisy
    if smooth > 1:
        heat = F.avg_pool2d(heat, smooth, stride=1, padding=smooth // 2)
    # remove the batch and channel dimensions and subtracts the smallest value from every px so the min is zero
    heat = heat[0, 0] - heat.min()
    peak = heat.max()
    return (heat / peak if peak > 0 else torch.zeros_like(heat)), logits