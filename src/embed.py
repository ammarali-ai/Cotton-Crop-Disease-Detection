"""ImageNet-pretrained EfficientNet-B0 embeddings (the network is NOT trained on this
data). Used only to find repeat photos of the same leaf before splitting."""
import numpy as np, torch
from PIL import Image
import torchvision.transforms.v2 as T


def embed_paths(paths, batch=64):
    import timm
    torch.set_num_threads(4)
    m = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=0).eval()
    tf = T.Compose([T.ToImage(), T.Resize(224, antialias=True), T.ToDtype(torch.float32, scale=True),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            xb = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
            out.append(torch.nn.functional.normalize(m(xb), dim=1).numpy())
    return np.concatenate(out)
