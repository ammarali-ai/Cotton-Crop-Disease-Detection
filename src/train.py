"""Step 3: train a CNN from scratch or fine-tune an ImageNet backbone (timm).
The best epoch is chosen on VALIDATION accuracy only. The test split is
evaluated exactly once, after training, with the chosen checkpoint.

Settings follow the rice-leaf project's protocol so the two datasets are comparable.
Usage examples:
  python src/train.py --arch scratch_cnn --img 128 --epochs 18 --lr 2e-3 --wd 0.05
  python src/train.py --arch efficientnet_b0 --img 224 --epochs 8 --lr 1e-3 --wd 1e-4 --seed 42
"""
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn as nn
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(__file__))
from common import load_split, metrics, save_json, CLASSES

PRETRAINED = {  # timm model names (ImageNet weights downloaded from Hugging Face)
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "efficientnet_b2": "efficientnet_b2.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "resnet50": "resnet50.a1_in1k",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ScratchCNN(nn.Module):
    """Plain 5-block CNN (conv-BN-ReLU x2 + max-pool), global average pool, dropout, linear."""
    def __init__(self, n_classes, widths=(32, 64, 128, 192, 256)):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers += [nn.Conv2d(c_in, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class ArrayDS(Dataset):
    def __init__(self, x, y, tf):
        self.x, self.y, self.tf = x, y, tf

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = torch.from_numpy(self.x[i]).permute(2, 0, 1)  # uint8 CHW
        return self.tf(img), int(self.y[i])


def build(arch, n, pretrained=True):
    if arch == "scratch_cnn":
        return ScratchCNN(n)
    import timm
    return timm.create_model(PRETRAINED[arch], pretrained=pretrained, num_classes=n, drop_rate=0.2)


@torch.no_grad()
def predict(model, loader, tta=False):
    model.eval()
    out, ys = [], []
    for xb, yb in loader:
        logits = model(xb)
        if tta:
            logits = logits.softmax(1) + model(torch.flip(xb, dims=[3])).softmax(1)
        out.append(logits)
        ys.append(yb)
    return torch.cat(out), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", default="models")
    ap.add_argument("--splits", default="splits.csv")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(4)
    name = a.tag or f"{a.arch}_seed{a.seed}"

    xtr, ytr, _ = load_split(a.data, "train", splits=a.splits)
    xva, yva, _ = load_split(a.data, "val", splits=a.splits)
    norm = [T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
    train_tf = T.Compose([T.RandomResizedCrop(a.img, scale=(0.5, 1.0), antialias=True),
                          T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15),
                          T.ColorJitter(0.2, 0.2, 0.2, 0.02)] + norm)
    eval_tf = T.Compose([T.Resize(a.img, antialias=True)] + norm)
    g = torch.Generator().manual_seed(a.seed)
    tr = DataLoader(ArrayDS(xtr, ytr, train_tf), batch_size=a.bs, shuffle=True, num_workers=2, generator=g,
                    drop_last=True, persistent_workers=True)
    va = DataLoader(ArrayDS(xva, yva, eval_tf), batch_size=64, num_workers=2, persistent_workers=True)

    model = build(a.arch, len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tr), pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    os.makedirs(a.models, exist_ok=True)
    ckpt = os.path.join(a.models, f"{name}.pt")
    hist, best = [], (-1, 1e9)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tl, n = 0.0, 0
        for xb, yb in tr:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step(); sched.step()
            tl += loss.item() * len(yb); n += len(yb)
        logits, ys = predict(model, va)
        vloss = nn.functional.cross_entropy(logits, ys).item()
        vacc = (logits.argmax(1) == ys).float().mean().item()
        hist.append({"epoch": ep, "train_loss": tl / n, "val_loss": vloss, "val_accuracy": vacc,
                     "minutes": round((time.time() - t0) / 60, 1)})
        print(json.dumps(hist[-1]), flush=True)
        if (vacc, -vloss) > (best[0], -best[1]):
            best = (vacc, vloss)
            torch.save(model.state_dict(), ckpt)
    # decide on horizontal-flip TTA using VALIDATION only
    model.load_state_dict(torch.load(ckpt))
    l0, yv = predict(model, va)
    l1, _ = predict(model, va, tta=True)
    acc0 = (l0.argmax(1) == yv).float().mean().item()
    acc1 = (l1.argmax(1) == yv).float().mean().item()
    use_tta = acc1 > acc0
    # single test evaluation with the validation-selected checkpoint
    xte, yte, paths = load_split(a.data, "test", splits=a.splits)
    te = DataLoader(ArrayDS(xte, yte, eval_tf), batch_size=64, num_workers=2)
    logits, ys = predict(model, te, tta=use_tta)
    pred = logits.argmax(1).numpy()
    best_ep = max(hist, key=lambda h: (h["val_accuracy"], -h["val_loss"]))["epoch"]
    res = {"model": name, "arch": a.arch, "pretrained": PRETRAINED.get(a.arch, "none (random init)"),
           "params": vars(a), "n_parameters": sum(p.numel() for p in model.parameters()),
           "best_epoch_by_val": best_ep, "val_accuracy_at_best": best[0], "history": hist,
           "val_accuracy_no_tta": acc0, "val_accuracy_hflip_tta": acc1, "tta_used_on_test": use_tta,
           "splits_file": a.splits,
           "train_minutes": round((time.time() - t0) / 60, 1), "test": metrics(ys.numpy(), pred),
           "test_predictions": [{"path": p, "true": CLASSES[t], "pred": CLASSES[q]} for p, t, q in zip(paths, ys.tolist(), pred.tolist())]}
    save_json(res, os.path.join(a.out, f"{name}.json"))
    print("TEST", name, "acc", round(res["test"]["accuracy"], 4), "macro-F1", round(res["test"]["macro_f1"], 4))


if __name__ == "__main__":
    main()
