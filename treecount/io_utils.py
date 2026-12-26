"""Read images and write boxes, distribution map, CSV and GeoJSON."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Rectangle
from PIL import Image


def read(path):
    """Return (RGB array, geo) where geo is (transform, crs) for a GeoTIFF, else None."""
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        with rasterio.open(path) as src:
            image = np.moveaxis(src.read([1, 2, 3]), 0, -1).copy()
            return image, (src.transform, src.crs) if src.crs else None
    return np.array(Image.open(path).convert("RGB")), None


def save(out, name, image, boxes, scores, geo):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    table = pd.DataFrame(boxes.round(1), columns=["xmin", "ymin", "xmax", "ymax"])
    table["score"] = scores.round(3)

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5))
    a.imshow(image)
    a.set_title(f"Detections: {len(boxes)} trees")
    a.axis("off")
    for x0, y0, x1, y1 in boxes:
        a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="yellow"))
    h, w = image.shape[:2]
    heat = b.hist2d(cx, cy, bins=4, range=[[0, w], [0, h]], cmap="YlGn")
    b.scatter(cx, cy, s=12, c="red")
    b.invert_yaxis()
    b.set_aspect("equal")
    b.set_title("Tree distribution (pixels)")
    fig.colorbar(heat[3], ax=b, label="trees per cell")
    fig.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    if geo and len(boxes):
        from rasterio.warp import transform
        east, north = geo[0] * (cx, cy)
        lon, lat = transform(geo[1], "EPSG:4326", list(east), list(north))
        table["lon"], table["lat"] = np.round(lon, 7), np.round(lat, 7)
        features = [{"type": "Feature",
                     "geometry": {"type": "Point", "coordinates": [float(o), float(t)]},
                     "properties": {"tree_id": i + 1, "score": float(s)}}
                    for i, (o, t, s) in enumerate(zip(table.lon, table.lat, table.score))]
        (out / f"{name}.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": features}))
    table.to_csv(out / f"{name}.csv", index=False)
