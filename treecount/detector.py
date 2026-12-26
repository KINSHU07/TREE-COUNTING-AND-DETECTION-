"""Load a DeepForest (RetinaNet, ResNet-50 + FPN) model and detect trees."""
import numpy as np
import torch

REPO = "kinnnnnn11/tree-counter"   # fine-tuned weights (about 129 MB)


def load(kind="finetuned"):
    from deepforest import main
    model = main.deepforest()      # pretrained tree-crown weights
    if kind == "finetuned":
        model.load_model(REPO)
    return model


def detect(model, image, conf=0.3, nms=0.05, patch=400, overlap=0.25):
    """image: HxWx3 uint8. Returns (boxes [N,4], scores [N]). Large images are tiled."""
    from torchvision.ops import nms as suppress
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = model.model.to(device).eval()
    net.score_thresh, net.nms_thresh = conf, nms

    def starts(n):
        if n <= patch:
            return [0]
        return list(range(0, n - patch, int(patch * (1 - overlap)))) + [n - patch]

    boxes, scores = [], []
    for y in starts(image.shape[0]):
        for x in starts(image.shape[1]):
            tile = torch.from_numpy(image[y:y + patch, x:x + patch].copy())
            tile = tile.permute(2, 0, 1).float().to(device) / 255
            with torch.no_grad():
                out = net([tile])[0]
            boxes.append(out["boxes"].cpu() + torch.tensor([x, y, x, y]))
            scores.append(out["scores"].cpu())
    boxes, scores = torch.cat(boxes).float(), torch.cat(scores)
    if len(boxes) and max(image.shape[:2]) > patch:
        keep = suppress(boxes, scores, 0.15)       # remove duplicates between tiles
        boxes, scores = boxes[keep], scores[keep]
    return boxes.numpy().astype(np.float64), scores.numpy()
