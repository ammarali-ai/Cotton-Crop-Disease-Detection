"""Predict the disease class of one cotton leaf photo with a trained checkpoint.
Usage: python src/predict.py --image leaf.jpg --arch convnext_tiny --weights models/convnext_tiny_seed42.pt
This is a portfolio/research demo, not a validated agronomic tool."""
import argparse, os, sys
import torch
import torchvision.transforms.v2 as T
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from common import CLASSES
from train import build, MEAN, STD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--img", type=int, default=224)
    a = ap.parse_args()
    model = build(a.arch, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.eval()
    tf = T.Compose([T.ToImage(), T.Resize((256, 256), antialias=True), T.Resize(a.img, antialias=True),
                    T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    x = tf(Image.open(a.image).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        p = model(x).softmax(1)[0]
    for i in p.argsort(descending=True)[:3]:
        print(f"{CLASSES[i]:<26} {100 * p[i]:.1f}%")


if __name__ == "__main__":
    main()
