from __future__ import annotations

import torch
import torch.nn.functional as F

# this our epsilon 0.000001, it is there to be added to the numerator and denom to prevent divison by zero for the metrics
EPS = 1e-6

'''
This calculates two metrics for each image the Dice coefficent and the Intersection over Union (IoU)

Dice coefficient measures how much of the predicted mask overlaps with the actual mask
An example would be if the predicted predicts 100px and so does the model and 80px overlap then the dice score would be approx 0.80
the higher the better
The formula for Dice is Dice = (2*|A AND B|) / (|A| + |B|) where A is the actual mask and B is the predicted mask

IoU measures how much the predicted and actual masks overlap compared to the total area covered by either mask
If we use the same example of 100px and 80px over lap then the combined area would be 120px since the overlap is only counted once. This would make the
IoU 80 / 120 = 0.67 (hehe 6767)
The formula for IoU is IoU = (|A AND B|) / (|A OR B|)

Both formulas are 0 to 1 with the higher the result the better
'''
def dice_iou_per_image(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    # this converts our logits being produced by the U-Net (see model.py) to binary predictions, threshold check is just to make sure its polyp and not background
    pred = (torch.sigmoid(logits) >= threshold).float()
    # model.py tensor shape was (B, C, H, W) so 0 for batch, 1 for channels, 2 for height, and 3 for width so we are performing calculations on everything but batch
    dims = (1, 2, 3)
    # This calculates our intersection so pred * target gets if the pred matches the actual then adds that to the sum so at the end we got the total num of overlapping pixels
    inter = (pred * target).sum(dims)
    # counts two things, the total num of predicted pixels, and the actual num of pixels labeled as a polyp
    pred_sum, target_sum = pred.sum(dims), target.sum(dims)
    
    dice = (2 * inter + EPS) / (pred_sum + target_sum + EPS)
    iou = (inter + EPS) / (pred_sum + target_sum - inter + EPS)
    return dice, iou

# Calculates dice loss which helps the model learn to improve its segmentation, it doesnt convert probabilites into binary without a threshold like the above
def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # converts logits into probabilites but not into binary because we want to preserve the models probability info when calculating the loss
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (probs * target).sum(dims)
    # calculates the denominator used in the dice calculation 
    denom = probs.sum(dims) + target.sum(dims)
    # calculates dice and subtracts it from 1 because loss functions are designed so lower values are better and the model is encouraged to minimize dice loss
    return (1 - (2 * inter + EPS) / (denom + EPS)).mean()

'''
Ths combines two different loss functions, Binary Cross Entropy (BCE) and Soft Dice loss
BCE evaluates how well the model predicts each individual pixel 
It penealizes any incorrect predictions especially if they are confident incorrect predictions
Soft dice loss measures how well the predicted polyp region overlaps with the actual which is what we did above
Our final loss is the combination of the both since the two provide complimentary ways to measure prediction errors 
'''
def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target) + soft_dice_loss(logits, target)