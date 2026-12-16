import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data import LV

SIZE = 256
CLASSES = 4
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class Block(nn.Sequential):
    def __init__(self, inputs, outputs):
        """
        Two 3x3 convolutions, each followed by batch norm and ReLU.
        :param inputs: channels coming in
        :param outputs: channels going out
        """
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, width=32, depth=4):
        """
        U-Net that gives a score for each class at every pixel.
        :param width: channels on the first level, doubled after every pooling
        :param depth: how many times the image is halved
        """
        super().__init__()
        sizes = [width * 2 ** level for level in range(depth + 1)]
        self.encoder = nn.ModuleList([Block(1, sizes[0])] + [Block(sizes[k], sizes[k + 1]) for k in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.ModuleList(nn.ConvTranspose2d(sizes[k + 1], sizes[k], 2, stride=2)
                                      for k in reversed(range(depth)))
        self.decoder = nn.ModuleList(Block(2 * sizes[k], sizes[k]) for k in reversed(range(depth)))
        self.head = nn.Conv2d(sizes[0], CLASSES, 1)

    def forward(self, x):
        """
        Down through the encoder, then back up through the decoder with the skip connections.
        :param x: batch of images (N, 1, H, W)
        :return: class scores (N, CLASSES, H, W)
        """
        skips = []
        for level, block in enumerate(self.encoder):
            x = block(x if level == 0 else self.pool(x))
            skips.append(x)
        skips.pop()
        for upsample, block in zip(self.upsample, self.decoder):
            x = block(torch.cat([skips.pop(), upsample(x)], dim=1))
        return self.head(x)


def prepare(frames):
    """
    Resize frames for the network and scale them to [0, 1].
    :param frames: uint8 images
    :return: float tensor (N, 1, SIZE, SIZE)
    """
    images = [cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in frames]
    return torch.from_numpy(np.stack(images).astype(np.float32) / 255.0)[:, None]


def standardize(batch):
    """
    Give every image zero mean and unit std, so brightness and gain matter less.
    :param batch: tensor (N, 1, H, W)
    :return: standardized tensor of the same shape
    """
    mean = batch.mean(dim=(1, 2, 3), keepdim=True)
    std = batch.std(dim=(1, 2, 3), keepdim=True)
    return (batch - mean) / (std + 1e-6)


def clean(mask):
    """
    Opening to remove specks, then keep the largest blob and fill its holes.
    :param mask: boolean mask
    :return: cleaned boolean mask, empty if nothing is left
    """
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return np.zeros(mask.shape, bool)
    largest = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contours, _ = cv2.findContours(largest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled.astype(bool)


class Segmenter:
    def __init__(self, path="models/unet.pt"):
        """
        Load the trained U-Net, on the GPU if there is one.
        :param path: checkpoint saved by train.py
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(path, map_location="cpu")
        self.network = UNet()
        self.network.load_state_dict(checkpoint["weights"])
        self.network.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, frames, cleaning=True):
        """
        Find the left ventricle in every frame.
        :param frames: uint8 frames (N, H, W)
        :param cleaning: apply clean() to every mask
        :return: boolean masks (N, H, W) at the original size
        """
        height, width = frames.shape[1:]
        masks = []
        for batch in prepare(frames).split(16):
            logits = self.network(standardize(batch.to(self.device)))
            probabilities = F.interpolate(logits.softmax(1), size=(height, width), mode="bilinear", align_corners=False)
            for mask in (probabilities.argmax(1) == LV).cpu().numpy():
                masks.append(clean(mask) if cleaning else mask)
        return np.stack(masks)
