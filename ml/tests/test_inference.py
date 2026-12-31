import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

# lets us also look in the ml directory so it can find the files in there
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explain import GradCAM, ig_attribution, integrated_gradients
from inference import Predictor, decide_finding, heatmap_to_rgba, mask_to_rgba
from make_fake_data import make_dataset
from model import ResNetUNet
import train as train_module

# generates a random image for testing without needing an actual colonscopy image
def rand_image(w=120, h=80, seed=0):
    rng = np.random.default_rng(seed)
    '''
    rng.random((h, w, 3)) generates a bunch of random numbers between 0 and 1, height, width, channel dimensions
    then we do * 255 to scale the values from 0-1 to 0-255 so which is standard for iamge color values
    .astype("uint8") converts the values into unsigned 8-bit integers (0-255)
    Image.fromarray() converts the numpy array into a PIL image that the image processing code can use
    a whole lot to say this makes a random RGB image we can use to test our prediction pipeline
    '''
    return Image.fromarray((rng.random((h, w, 3)) * 255).astype("uint8"))

# creates a demonstration predictor and manually adjusts the final layer so we can control the output
def forced(bias: float, **kw) -> Predictor:
    # creates an untrained demo model we can use
    p = Predictor.untrained_demo(img_size=64, **kw)
    # tells torch to not track gradients since we will manually change weights in testing
    with torch.no_grad():
        # small positive weights keep the heatmap meaningful, bias decides the finding
        p.model.head.weight.fill_(0.01)
        # Sets every bias value in that output layer to the value in the arg
        p.model.head.bias.fill_(bias)
    return p

# tests heatmap dimensions, value range, and cleans up properly
def test_gradcam_shape_range_and_leaves_model_untouched():
    model = ResNetUNet("resnet18", pretrained=False)
    x = torch.randn(1, 3, 64, 96)
    with GradCAM(model) as cam:
        logits = cam.forward(x)
        heat = cam.heatmap(logits)
    # heatmap should match original input dimensions 
    assert heat.shape == (64, 96)
    # all heatmap values should be between 0 and 1
    assert 0 <= heat.min().item() and heat.max().item() <= 1
    # there shouldnt be any gradients left over 
    assert all(p.grad is None for p in model.parameters()) 
    # the forward hook should have been removed when we left the with block
    assert not model.layer4._forward_hooks 
    # model should be in eval mode not training 
    assert not model.training

# tests that trying to generate a heatmap without a forward pass fails
def test_gradcam_requires_forward_first():
    model = ResNetUNet("resnet18", pretrained=False)
    with GradCAM(model) as cam:
        with pytest.raises(RuntimeError):
            cam.heatmap(torch.zeros(1, 1, 8, 8))

# tests that a gradcam still works with a frozen encoder
def test_gradcam_works_with_frozen_encoder():
    model = ResNetUNet("resnet18", pretrained=False)
    model.set_encoder_trainable(False)
    with GradCAM(model) as cam:
        heat = cam.heatmap(cam.forward(torch.randn(1, 3, 64, 64)))
    assert heat.shape == (64, 64)

# tests that the gradcam applied to the final decoder layer produces the same heatmap regardless of selected region
def test_gradcam_at_the_last_decoder_layer_is_just_the_models_output_map():
    torch.manual_seed(1)
    model = ResNetUNet("resnet18", pretrained=False).eval()
    with torch.no_grad():
        model.head.weight.fill_(0.01)
        model.head.bias.fill_(0.3)
    x = torch.randn(1, 3, 64, 64)
    left, right = torch.zeros(1, 1, 64, 64), torch.zeros(1, 1, 64, 64)
    # left has left half of the image filled with 1s, right gets the right half
    left[..., :32], right[..., 32:] = 1, 1
    with GradCAM(model) as cam: 
        logits = cam.forward(x)
        h_left, h_right = cam.heatmap(logits, left), cam.heatmap(logits, right)
    # the region you ask about makes no difference
    assert torch.allclose(h_left, h_right, atol=1e-5)
    expected = torch.relu(logits[0, 0] - model.head.bias[0])
    # same 0 to 1 rescaling the heatmap gets
    expected = (expected - expected.min()) / (expected.max() - expected.min())
    # it is the output map, rescaled
    assert torch.allclose(h_left, expected, atol=1e-4)

# tests that integrated gradients attributions add up to the models score change and that selecting diff regions produces diff normalized heatmaps
def test_integrated_gradients_follow_the_region_and_add_up():
    torch.manual_seed(0)
    model = ResNetUNet("resnet18", pretrained=False).eval()
    x = torch.randn(1, 3, 32, 32)
    everywhere = torch.ones(1, 1, 32, 32, dtype=torch.bool)
    attr, logits, _ = ig_attribution(model, x, everywhere, steps=32)
    with torch.no_grad():
        change = (logits.sum() - model(torch.zeros_like(x)).sum()).item()
    # completeness, attributions sum to the score change
    assert attr.sum().item() == pytest.approx(change, rel=0.02, abs=1e-3)

    left, right = torch.zeros(1, 1, 32, 32, dtype=torch.bool), torch.zeros(1, 1, 32, 32, dtype=torch.bool)
    left[..., :16], right[..., 16:] = True, True
    h_left, _ = integrated_gradients(model, x, left)
    h_right, _ = integrated_gradients(model, x, right)
    assert h_left.shape == (32, 32) and 0 <= h_left.min() and h_left.max() <= 1
    # different question, different answer
    assert abs(torch.corrcoef(torch.stack([h_left.flatten(), h_right.flatten()]))[0, 1].item()) < 0.99

    # i hate testing i hate testing i hate testing i hate testing i hate testing

# tests that the prediction outputs match the original image dimensions and expected data types
def test_output_matches_original_image_size_not_model_size():
    # makes a model that produces with high probabilites (forced(10)) and runs that through the prediction pipeline
    pred = forced(10).predict(rand_image(w=150, h=70))
    # predicitons should match og size
    assert pred.mask.shape == (70, 150) and pred.probs.shape == (70, 150) and pred.heatmap.shape == (70, 150)
    # mask should have all bool values and the heatmap should have floating point values
    assert pred.mask.dtype == bool and pred.heatmap.dtype == np.float32

# tests that a strong polyp pred produces a detection, high conf, and a heatmap
def test_polyp_everywhere_is_detected_with_high_confidence_and_heatmap():
    pred = forced(10).predict(rand_image())
    # pipeline reports a polyp was detected and each pixel in the segmentation mask is true
    assert pred.detected and pred.mask.all()
    # the confidence should be greater than 99.9% 
    assert pred.confidence > 0.999
    # there should be a heatmap generated 
    assert pred.heatmap is not None

# tests that clear image produces no detection, high conf, and no heatmap
def test_no_polyp_anywhere_is_not_detected_with_high_confidence_and_no_heatmap():
    # terrible ahh prediction 
    pred = forced(-10).predict(rand_image())
    # there shouldnt be any polyp detected or any true pixels in the mask
    assert not pred.detected and not pred.mask.any()
    # should still have high confidence that theres no polyp 
    assert pred.confidence > 0.999  
    # a heatmap shouldnt be generated when theres no detection 
    assert pred.heatmap is None

# tests detection, conf, and min-area rules using known probability maps
def test_decision_rules_on_known_probability_maps():
    # a clear polyp, its a 100x100 probability map where every pixel starts at 0.05 
    probs = torch.full((100, 100), 0.05)
    # 20x20 square in the center has a 0.9 probability 
    probs[40:60, 40:60] = 0.9
    mask, detected, conf, area = decide_finding(probs, threshold=0.5, min_area_frac=0.001)
    # a polyp should be detected with 400 trye pixels (20 x 20 = 400), and that should be approx 4% of the image (400 / 10000)
    assert detected and mask.sum() == 400 and area == pytest.approx(0.04)
    # confidence should be approx0.9 since all detected pixels have a prob of 0.9
    assert conf == pytest.approx(0.9) 

    # creates a probability map where each pixel has a probability of 0.2
    _, detected, conf, _ = decide_finding(torch.full((100, 100), 0.2), 0.5, 0.001)
    # no polyp should be detected since all pixels are below the threshold and conf shpuld be 0.8 since 1-max_prob when no detection 
    assert not detected and conf == pytest.approx(0.8)

    # creates a probability map with 10000 pixels with 5 pixels having a prob of 0.95 and the remaining 0
    speck = torch.zeros(100, 100)
    speck[0, :5] = 0.95
    _, detected, conf, _ = decide_finding(speck, 0.5, min_area_frac=0.01)
    # there shouldnt be a detection since its 0.05% image which is too small but conf should be low since 1 - .95 = 0.05
    assert not detected and conf == pytest.approx(0.05, abs=1e-6)

    # same tiny region as above but with a lower min area req
    _, detected, conf, _ = decide_finding(speck, 0.5, min_area_frac=0.0001)
    # now there should be a finding with high conf 
    assert detected and conf == pytest.approx(0.95, abs=1e-6)

# tests that detections below the minimum area are rejected 
def test_minimum_area_rule_applies():
    # impossible prediction since it requires 150% of the image to be detected 
    pred = forced(10, min_area_frac=1.5).predict(rand_image())
    # there should be no detection since nothing meets the reqs
    assert not pred.detected
    # should have very low conf since rejected detection does conf = 1 - max probability
    assert pred.confidence < 0.001  

# tests confidence always stays between 1 and 0 across random models
def test_confidence_is_always_between_0_and_1_on_random_models():
    for seed in range(4):
        p = Predictor.untrained_demo(img_size=64, seed=seed)
        # random kid
        r = p.predict(rand_image(seed=seed))
        assert 0 <= r.confidence <= 1
        if r.detected:
            assert r.confidence >= 0.5

# tests that higher temps produces softer probabilites and rejects invalid temps
def test_temperature_softens_probabilities():
    # higher temp = more extreme predicted probabilites 
    sharp = Predictor.untrained_demo(img_size=64, seed=3, temperature=1.0)
    soft = Predictor.untrained_demo(img_size=64, seed=3, temperature=5.0)
    img = rand_image(seed=3)
    # the lower temp should have a better max prob since our sigmoid uses logits / temp
    assert soft.predict(img).details["max_prob"] <= sharp.predict(img).details["max_prob"] + 1e-6
    with pytest.raises(ValueError):
        Predictor.untrained_demo(img_size=64, temperature=0)

# tests that repeated predictions with the same model produces identical results
def test_deterministic():
    p = Predictor.untrained_demo(img_size=64, seed=2)
    img = rand_image(seed=5)
    a, b = p.predict(img), p.predict(img)
    # both predictions should be the same
    assert a.detected == b.detected and a.confidence == b.confidence and np.array_equal(a.mask, b.mask)

# tests that diff img types are handled correctly
def test_handles_grayscale_rgba_and_palette_images():
    p = forced(10)
    # L is grayscale, RGB duh, P is a palette based image where pixel values ref a color palette 
    for mode in ("L", "RGBA", "P"):
        # creates a random rgb image and converts it to the format
        img = rand_image().convert(mode)
        # each conversion should return a mask with the correct dimensions
        assert p.predict(img).mask.shape == (80, 120)

# tests rejection of big imgs
def test_refuses_absurdly_large_images():
    p = forced(10)

    # fake image like obj that would be 10000 x 10000 pixels aka 100 mil pixels
    class Huge:  
        width, height = 10000, 10000
        size = (10000, 10000)
    with pytest.raises(ValueError, match="too large"):
        p.predict(Huge())

# tests seg masks and heatmaps covert into properly formatted RGBA overlays
def test_overlay_images():
    # makes an empty boolean mask thats 5px tall 7px wide, each starts false
    m = np.zeros((5, 7), dtype=bool)
    # Makes a 2x2 true region
    m[1:3, 2:4] = True
    rgba = np.asarray(mask_to_rgba(m))
    '''
    rgba.shape == (5, 7, 4) cuz the height should be 5, width 7, and 4 channels (RGBA)
    set(np.unique(rgba[..., 3])) == {0, 255} checks the alpha channel
        rgba[..., 3] selects the fourth channel
        then unique just gets distinct vaalues and then we put them in a hashset
        The numbers should be 0 for transparent and 255 for fully opaque hence the {0, 255}
    '''
    assert rgba.shape == (5, 7, 4) and set(np.unique(rgba[..., 3])) == {0, 255}
    # This is just checking the number of fully opaque pixels match the num of true pixels in the og mask
    assert (rgba[..., 3] == 255).sum() == m.sum()

    # creates 35 evenly spaced values between 0 and 1 then reshapes it into a 5x7 heatmap
    heat = np.linspace(0, 1, 35, dtype=np.float32).reshape(5, 7)
    # converts to rgba img then a numpy array
    h = np.asarray(heatmap_to_rgba(heat))
    # the first pixel should have a heat intensity of 0 and the last should have 1 so it should be transparent and opaque
    assert h[0, 0, 3] == 0 and h[-1, -1, 3] == 255 
    # Just says transparency should increase as heat intensity increases, should be a big comment by its christmas eve and im burnt out
    assert np.all(np.diff(h.reshape(-1, 4)[:, 3].astype(int)) >= 0)

@pytest.fixture(scope="module")
def trained_ckpt(tmp_path_factory):
    # makes temp ckpt directory
    tmp = tmp_path_factory.mktemp("ckpt")
    # makes a dataset with fake data
    make_dataset(tmp / "data", "synthetic", n=24, size=64, seed=4)
    # trains the model, lots of args... why did I make it like this
    out = train_module.main(["--train-on", "synthetic", "--data-root", str(tmp / "data"), "--out-root", str(tmp / "w"), "--splits-dir", str(tmp / "s"), "--no-pretrained", "--img-size", "64", "--batch-size", "4", "--epochs", "2", "--workers", "0", "--device", "cpu", "--run-name", "svc"])
    return Path(out["run_dir"]) / "best.pt"

# tests that a trained checkpoint loads correctly and has the right predictor config
def test_from_checkpoint_reads_version_size_and_predicts(trained_ckpt):
    # loads the trained predictor 
    p = Predictor.from_checkpoint(trained_ckpt)
    assert p.img_size == 64 and not p.is_demo and p.temperature == 1.0
    assert p.version.startswith("unet-resnet18-synthetic-ep")
    assert 0 <= p.predict(rand_image()).confidence <= 1

# tests that the predictor automatically reads a calibration file and allows the user to override its temp
def test_calibration_file_next_to_weights_is_used_and_can_be_overridden(trained_ckpt):
    cal = trained_ckpt.parent / "calibration.json"
    cal.write_text(json.dumps({"temperature": 2.5}))
    try:
        assert Predictor.from_checkpoint(trained_ckpt).temperature == 2.5
        assert Predictor.from_checkpoint(trained_ckpt, temperature=1.5).temperature == 1.5
    finally:
        # deletes temp calibration file after the test finishes
        cal.unlink()