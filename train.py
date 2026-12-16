import argparse
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import data
from model import CLASSES, SIZE, UNet, prepare, standardize


def resize_labels(labels):
    """Shrink a label map to SIZE x SIZE without mixing classes: resize each class, then argmax."""
    channels = [cv2.resize((labels == k).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                for k in range(CLASSES)]
    return np.argmax(np.stack(channels), axis=0)


def load(group, device):
    """All ED and ES frames of a split, both views, as image and label tensors on device."""
    images, labels = [], []
    for patient in data.patients(group):
        for view in data.VIEWS:
            for phase in ("ED", "ES"):
                image, label, _ = data.frame(patient, view, phase)
                images.append(image)
                labels.append(resize_labels(label))
    return prepare(images).to(device), torch.from_numpy(np.stack(labels)).long().to(device)


def uniform(low, high, shape, device):
    """Random numbers between low and high, with the given shape."""
    return low + (high - low) * torch.rand(shape, device=device)


def augment(images, labels):
    """Random rotation, zoom and shift (labels move too), then gamma, brightness, contrast, blur and noise."""
    count, device = images.shape[0], images.device
    angle = uniform(-math.radians(10), math.radians(10), (count,), device)
    scale = uniform(0.85, 1.15, (count,), device)
    shift = uniform(-0.08, 0.08, (count, 2), device)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    labels = F.grid_sample(labels[:, None].float(), grid, mode="nearest", padding_mode="zeros",
                           align_corners=False)[:, 0].long()
    images = images.clamp(0.0, 1.0) ** torch.exp(uniform(-0.4, 0.4, (count, 1, 1, 1), device))
    images = images * uniform(0.8, 1.2, (count, 1, 1, 1), device) + uniform(-0.1, 0.1, (count, 1, 1, 1), device)
    if torch.rand(1).item() < 0.3:
        factor = 0.4 + 0.4 * torch.rand(1).item()
        small = F.interpolate(images, scale_factor=factor, mode="bilinear", align_corners=False)
        images = F.interpolate(small, size=images.shape[-2:], mode="bilinear", align_corners=False)
    images = images + torch.randn_like(images) * uniform(0.0, 0.05, (count, 1, 1, 1), device)
    return images, labels


def loss_function(logits, target):
    """Cross-entropy plus 1 - mean soft Dice of the three heart classes."""
    cross_entropy = F.cross_entropy(logits, target)
    probabilities = logits.softmax(1)
    onehot = F.one_hot(target, CLASSES).permute(0, 3, 1, 2).float()
    overlap = (probabilities * onehot).sum(dim=(0, 2, 3))
    total = probabilities.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    dice = (2.0 * overlap + 1.0) / (total + 1.0)
    return cross_entropy + 1.0 - dice[1:].mean()


@torch.no_grad()
def validation_dice(network, images, labels, batch=32):
    """Mean Dice of the three heart classes on held-out images, batch images at a time."""
    network.eval()
    scores = []
    for start in range(0, len(images), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = network(standardize(images[start:start + batch])).argmax(1)
        target = labels[start:start + batch]
        for k in range(1, CLASSES):
            overlap = ((prediction == k) & (target == k)).sum(dim=(1, 2)).float()
            total = ((prediction == k).sum(dim=(1, 2)) + (target == k).sum(dim=(1, 2))).float()
            scores.append(torch.where(total > 0, 2.0 * overlap / total.clamp(min=1.0), torch.ones_like(total)))
    network.train()
    return float(torch.cat(scores).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out", default="models/unet.pt")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    images, labels = load("training", "cuda")
    validation = load("validation", "cuda")
    network = UNet().cuda()
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=1e-4)
    batch, steps = 16, len(images) // 16
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=args.epochs * steps,
                                                    pct_start=0.05)
    best, history, started = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(images), device="cuda")
        running = 0.0
        for step in range(steps):
            index = order[step * batch:(step + 1) * batch]
            inputs, targets = augment(images[index], labels[index])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = network(standardize(inputs))
            loss = loss_function(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()
        score = validation_dice(network, *validation)
        history.append({"epoch": epoch, "loss": running / steps, "validation": score})
        if score > best:
            best = score
            weights = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
            torch.save({"weights": weights, "epoch": epoch, "validation": best, "history": history}, args.out)
        print(f"epoch {epoch} loss {running / steps:.4f} validation dice {score:.4f} best {best:.4f} "
              f"time {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
