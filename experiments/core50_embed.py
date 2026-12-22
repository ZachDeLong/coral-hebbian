"""Embed CORe50 frames with a frozen ImageNet MobileNetV3-Small (the part-2 backbone).

    .venv/Scripts/python experiments/core50_embed.py --zip ~/data/core50/core50_128x128.zip --out ~/data/core50/core50_mnv3s.npz

CORe50 (Lomonaco & Maltoni 2017): 50 objects in 10 categories, 11 sessions
(different backgrounds/lighting), ~300 consecutive frames per object per session,
128x128 crops. Reads PNGs straight from the zip; nothing is extracted.

Output npz:
    emb      (N, 576) float16  global-average-pooled features (before the classifier)
    obj      (N,) int16        object id 0-49
    cat      (N,) int8         category id 0-9 (objects 5c..5c+4 share category c)
    session  (N,) int8         session 1-11
    frame    (N,) int16        frame index within the (session, object) clip
The backbone is frozen: on the board it is a compiled model, and only the
fast-weight head learns.
"""

import argparse
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

PATTERN = re.compile(r"s(\d+)/o(\d+)/C_\d+_\d+_(\d+)\.png$")


class ZipFrames(Dataset):
    def __init__(self, zip_path: Path, names: list[str], transform):
        self.zip_path, self.names, self.transform = zip_path, names, transform
        self._zf = None  # opened lazily so each DataLoader worker gets its own handle

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        with self._zf.open(self.names[i]) as f:
            img = Image.open(f).convert("RGB")
        return self.transform(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--every", type=int, default=1, help="keep every n-th frame")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    zip_path, out = args.zip.expanduser(), args.out.expanduser()

    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            m = PATTERN.search(name)
            if m:
                rows.append((name, int(m[1]), int(m[2]) - 1, int(m[3])))
    rows.sort(key=lambda r: (r[1], r[2], r[3]))
    rows = [r for r in rows if r[3] % args.every == 0]
    print(f"{len(rows)} frames")

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights).eval()
    # The weights' own preprocessing: resize to 224, ImageNet normalization.
    loader = DataLoader(ZipFrames(zip_path, [r[0] for r in rows], weights.transforms()),
                        batch_size=args.batch, num_workers=args.workers)

    embs, t0 = [], time.perf_counter()
    with torch.inference_mode():
        for i, x in enumerate(loader):
            embs.append(model.avgpool(model.features(x)).flatten(1).half().numpy())
            if i % 20 == 0:
                done = sum(len(e) for e in embs)
                print(f"{done}/{len(rows)}  {done / (time.perf_counter() - t0):.0f} img/s", flush=True)

    obj = np.array([r[2] for r in rows], dtype=np.int16)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, emb=np.concatenate(embs), obj=obj, cat=(obj // 5).astype(np.int8),
             session=np.array([r[1] for r in rows], dtype=np.int8),
             frame=np.array([r[3] for r in rows], dtype=np.int16))
    print(f"wrote {out} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
