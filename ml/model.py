'''
If this is the first time you've read code written by me, im so sorry
I like to comment a lot if its my first time doing something 
So this code is like majority comments
although I doubt anyone besides me will read this
or do I got motion like that??????
'''
'''
This code is a U-Net model with a pretrained ResNet encoder which means its a neural network that combines two architectures
1. U-Net: a neural network architecture that is designed for image segmentation. It identifies
   which pixels in a given image belong to a specific object, like a colon polyp
2. Pretrained ResNet encoder: uses an already trained ResNet model to analyze the input image and extract useful features
   such as edges, shapes, textures, and patterns
Basically, ResNet helps the model understand whats in an image, and U-Net is to help it identify exactly where the polyp is 
producing a pixel-level mask

The model is designed for image segmentation rather than traditional image classification.
In a classification model, the network might look at an image and just predict it contains a polyp.
In a segmentation model, the network looks at an image and predicts which individual pixels belong to the polyp.

This uses the same transfer-learning approach that was in ColonScan for the AI class but now isntead of just producing one 
classification, it produces a pixel-level prediction mask. This helps see exactly where the polyp is instead of just knowing that its there
'''
# allows us to use type hints that refer to classes or types that havent been defined yet
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

# This is just a dictionary that connects to encoders name with its pretained weights
_WEIGHTS = {
    "resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1,
    "resnet34": tvm.ResNet34_Weights.IMAGENET1K_V1,
}

'''
This is our convolutional block which is a reusable group of neural network layers
The nn.Sequential just means that the layers inside this class are automatically executed one after another in order
We are gonna use this block throughout the decoder to help with processing image features 
'''
class ConvBlock(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            # I really hate that I need to use # for comments in params
            # But anyways this is the first convolution layer
            # the Conv2d processes image features using small filters also known as kernels
            # in_ch is the number of input channels, which is the number of features that are coming into this layer
            # out_ch is the number of output channels, which is the number of features that will be produced by this layer
            # padding is just padding around the image
            # bias=False just disables the bias since BatchNorm will handle the normalization after
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), 
            # This is our batch normalization for the first covolution layer
            # It normalizes the output channels of the convolution which can help make training more stable 
            # and also it makes the network train more efficiently 
            nn.BatchNorm2d(out_ch), 
            # So techinically ReLU should've been something learned in the AI class but it was kind of a just teach it yourself kind of thing
            # It introduces non-linearity which allows the network to learn more complex patterns
            # inplace=True just means that PyTorch is allowed to modify the existing tensor instead of creating a new one
            nn.ReLU(inplace=True),
            # This is out second convolution layer, we just apply another convolution to process the features further
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), 
            nn.BatchNorm2d(out_ch), 
            nn.ReLU(inplace=True),
        )

'''
The decoder uses this to gradually increase the image resolution
It also combines decoder information with encoder information using a skip connection
From my understanding a skip connection is just a way of passing information from an earlier layer of a neural network directly to a later layer
this just helps the network to get that info without needing to pass it through every layer
'''
class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        '''
        This creates our convolutional block from above that processes combined features
        in_ch is the channels coming in from the previous layer
        skip_ch is the chancels coming from the encoders skip connection
        out_ch is the number of channels we want after processing
        We do in_ch + skip_ch because we are combining the features from the previous layer and the skip connection before passing them through the convolutions
        '''
        self.block = ConvBlock(in_ch + skip_ch, out_ch)

    '''
    The forward method defines how the input data flows through the network during the forward pass
    aka what happens when any data passes through this block
    x is the features coming from the previous decoder layer
    skip are the features coming from an encoder layer
    '''
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        '''
        ong this looks so much scarier than it is
        This is just increasing the spatial resolution of x so it matches the height and width of the skip connection
        So like if x is 16x16 and skip is 32x32 the interpolation icnreases x to 32x32
        This is just cuz we dont want to lose any information from the skip connection when we combine them
        bilinear is the method used to estimate the new pixel values
        aling_corners=False is just a setting for how interpolation is aligning the pixel coordinates
        '''
        x = F.interpolate(x, skip=skip.shape[-2:], mode="bilinear", align_corners=False)
        '''
        This is combining our decoder features (x) with our encoder features (skip) along the channel dimension 
        the channel dimension is the dimension that represents the different feature maps that a neural network has learned
        This still sounds kind of scary so the simpliest explanation I could find is that combining along the channel dimension lets the model
        consider both sets of information together 
        That dim=1 is saying to concatenate the channels but not the height or width
        This is the U-Net skip connection I was talking about earlier when I talked about U-Net
        The decoder recievs the high level information from deeper layers and spatial detail from earlier decoder bloxks
        Then we can process the combined features with out ConvBlock
        '''
        return self.block(torch.cat([x, skip], dim=1))

'''
This is our main U-Net model that accepts an image and produces a prediction for every pixel in the image
The input is (B, 3, H, W) which is B for batch size (how many images), 3 is the RGB color channels, H is image height, and W is image width
Output is (B, 1, H, W) where the 1 just meants theres only going to be one output channel since we are doing binary segmentation aka deciding 
if each pixel belongs to the polyp or background since theres only two predictions we dont need separate output channels since we can just have
that one channel represent the probability of the positive class (polyp) and have the background probability be its complement. So like the background 
would be black with there being a white spot where the polyp is. If we had to detect another type of tissue as well then we'd prob use 3 channels then.
The output contains logits tho, not probabilites. A logit is just the raw prediction and then we use sigmoid to convert it to a probability. 
H and W should only be multiples of 32 so it plays nice with the ResNet encoders structure 
'''
class ResNetUNet(nn.Module):
    def __init__(self, encoder: str = "resnet18", pretrained: bool = True):
        # This is just to initialize the PyTorch nn.module
        super().__init__()
        if encoder not in _WEIGHTS:
            raise ValueError(f"encoder must be one of {sorted(_WEIGHTS)}")
        # This is which ResNet arch we're using 
        self.encoder_name = encoder
        # If this is true then the parameters are frozen which means the encoder isnt allowed to learn
        self._encoder_frozen = False

        '''
        This is how we select the ResNet architecture that was specified 
        getattr(tvm, encoder) which is just saying if the encoder is like resnet18 then use tvm.resnet18 aka use resnet18 as our model
        for the weights part the pretrained=True just means load ImageNet pretrained weights or else start the model without any pretrained weights
        so all in all backbone is just representing the complete ResNet model
        '''
        backbone = getattr(tvm, encoder)(weights=_WEIGHTS[encoder] if pretrained else None)
        '''
        Soo resnet normally has a classification head at the end but we dont want a classification result, instead we want intermediate image features
        So in this section we split resnet into encoder stages
        Basically we just take the useful convolutional portions of ResNet and reuse them as our encoder

        The stem is the first part of resnet
        conv1 is that initial convolution that is only extracting basic image features, bn1 is batch normalization, and relu is our activation function
        This reduces the original image resolution by half so smth like 256x256 is 128x128
        It produces 64 feature channels aka it has 64 different ways to look at an image and find useful info
        '''
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        '''
        This is resnets max pooling layer which reduces the spatial resolution in half again
        so our previous 128x128 would become 64x64
        This helps the network process images at smaller resolutions 
        '''
        self.pool = backbone.maxpool
        '''
        All resnet layers holy w
        These are groups of residual blocks which means that each layer isnt actually an individual layer but multiple smaller building blocks called residual blocks
        these blocks are a small group of operations that work together to learn features
        layer1 is 1/4 of the original resolution for the image with 64 channels
        layer2 is 1/8 resolution with 128
        layers 3 and 4 is the deeper layers which means they extract more complex info about the image
        layer3 is 1/16 resoltuion with 256 channels
        and finally layer4 is 1/32 resolution with 512 channels
        I only figured out the difference in layers in case it needs to be used in the paper but if it doesnt I might cry
        '''
        self.layer1, self.layer2, self.layer3, self.layer4 = backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4

        '''
        So the stuff from stem to the previous line was the encoder now this builds the decoder
        The encoder reduces the image resoltuion and this does the opposite 
        The decoder gradually increases the resolution to reconstruct a detailed segmentation map that shows up which pixels belong to a polyp
        Each UpBlock does 3 things:
        1. Upsamples the previous decoder output
        2. Combines it with an encoder skip connection
        3. processes the combined features with convolutions
        So in self.up4 thats our first decoder block
        the input is 512 channels from layer4, the skip is the 256 channels from layer3, and the output is 256 channels
        This combines the deepest encoder features with layer3
        Im starting to get burnt out lowk so the other upblocks are self explanatory based off the first one, just figure it out again future me
        '''
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 32)
        '''
        The head is our final output layer 
        The final convolution converts our 32 feature channels into one output channel
        kernel_suize=1 just means each pixels feature values are combined to produce a single prediction value
        We use one channel since each pixel is a binary prediction of polyp or background
        This layer prodcues logits instead of probabilites like I mentioned at the top of this class
        '''
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    '''
    This is our forward pass which is actually something I did end up teaching myself in the AI class W me
    forward() is just being sued to describe how the input image travels through the model
    calling model(image) would also automatically run this method
    This isnt training the model by itself tho, its just performing the forward pass and producing predictions
    '''
    def forward(self, x: torch.Tesnor) -> torch.Tensor:
        # h and w stores the original img height and width which we need later to restore it after the encoder reduces the resolution
        h, w = x.shape[-2:]
        '''
        Below is how we have our encoder extract the image features
        So it passes the original image x through the stem layer which is the very start
        Then is applies max pooling and puts it through layer1 then that through 2 and so on
        When it reachs layer4 is will have a ton of high level info about the image but much of the spatial detail will have been reduced
        '''
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)

        '''
        Now we do all of our decoder stuff to reconstruct the images spatial information that was reduced by the decoder
        We start with the deepest encoder features which was s4 and then upsample and combine them with s3 which beings reconstruction the spatial info
        We continue this till we hit the final decoder block which will have reconstructed that spatial info
        '''
        d = self.up4(s4, s3)
        d = self.up3(d, s2)
        d = self.up2(d, s1)
        d = self.up1(d, s0)
        '''
        Ong this one looks like im doing some magic wizard stuff here 
        Its just restoring the original image size tho
        Cuz when the decoder increased the resoltuion it didnt actually explicitly resize the result to the orignal image dimensions
        So this just ensures the output mask has the same height and width as the original input image
        '''
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        '''
        Finally we pass our final decoder features through the output layer
        Remeber from earlier that it returns logits with shape (B, 1, H, W)
        Those logits can then be converted into probabilites with torch.sigmoid()
        '''
        return self.head(d)

    '''
    This method is just returning all the modules that belong to the encoder
    We keep these together in a list since sometimes we might want to free or unfreeze all encoder layers togther 
    The decoder is not included in this 
    '''
    def _encoder_modules(self):
        return [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]

    '''
    This method is just for allowing the encoder to learn
    if trainable is true then the parameters can be updated in training and if its false then the parameters are frozen and wont recieve any gradient updates
    This is useful for transfer learning since we can initially freeze the pretrained ResNet so that only the newly created decoder learns
    We can later unfreeze the encoder to allow the entire model to fine tune itself for polyp segmentation
    '''
    def set_encoder_trainable(self, trainable: bool) -> None:
        # just tracks whether the encoder is frozen or not
        self._encoder_frozen = not trainable
        for m in self._encoder_modules():
            for p in m.parameters():
                '''
                requires_grad controls whether PyTorch calculates gradients for this parameter during backpropagation
                so we just set it based on if its trainable or not
                '''
                p.requires_grad = trainable
        # if we just froze the encoder then we switch all of its modules to eval mode so we keep the learned weights and also keep the original BatchNorm stats (which is what the eval mode is gonna do)
        if self._encoder_frozen:
            for m in self._encoder_modules():
                '''
                BatchNorm normally tracks the running stats during training 
                eval() mode lets us prevent those stats from being updated
                We do this because its useful when freezing pretrained layers since we dont want their stored ImageNet stats changing during the decoder warmup
                '''
                m.eval()

    '''
    This is going to override pytorchs train() method which normally when you call model.train() it switches all modules into training mode
    We do put a special requirement however which is if the encoder is frozen then it should remain in eval mode even when the rest of the model is training 
    This is because we need to ensure the BatchNorm layers in the frozen encoder dont accidentally update their running statistics 
    '''
    def train(self, mode: bool = True):
        '''
        This calls the original PyTorch train() method
        This switches our model and its child modules into the requested training or evaluation mode
        '''
        super().train(mode)
        '''
        If we are entering training mode and the encoder is frozen then we put the encoder back intro eval mode
        The decoder remains in training mode
        '''
        if mode and self._encoder_frozen:
            for m in self._encoder_modules():
                m.eval()
        # This is just returning the model itself
        return self

'''
Its possible for a parameter to be learned during training so this just calculates the total number of parameters in the model
I'll be honest, at the time of me making this im not quite sure when I would use this but all the other model codes I saw online had this
and they are probably smarter than me so im being safe here
'''
def count_parameters(model: nn.Module) -> int:
    # p.numel() just returnss the total number of indiviual values contained in a parameter tensor
    return sum(p.numel() for p in model.parameters())

'''
FINALLY I KNOW THIS CODE
below saves the model
one more down is just to load those saved weights
only new thing is meta which is the metadata that could include which encoder was used or which image sized was used or the training config or a ton of other stuff
'''
def save_checkpoint(path: str | Path, model: ResNetUNet, meta: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "meta": meta}, path)

def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    meta = ckpt["meta"]
    model = ResNetUNet(meta["encoder"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), meta