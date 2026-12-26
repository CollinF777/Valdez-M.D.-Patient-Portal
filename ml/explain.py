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
    def __init__(self, model: torch.nn.Module, layer_name: str = "layer4"):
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