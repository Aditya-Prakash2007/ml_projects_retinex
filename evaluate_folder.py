"""
evaluate_folder.py  -  score a folder of enhanced images. Works for YOUR method and for every baseline,
so all methods are measured by exactly the same code.

Put it next to retinex_v2.py (it reuses its psnr / ssim).

Paired (LOL):   py -3.11 evaluate_folder.py --name ours --pred D:/Retinex/out_lol --gt D:/LOL/eval15/high
Unpaired NIQE:  py -3.11 evaluate_folder.py --name ours --pred D:/Retinex/out_lime --niqe
Both:           add --gt and --niqe together.

Optional packages (not required for PSNR/SSIM):
  pip install lpips     -> LPIPS   (downloads small weights on first use: needs internet)
  pip install pyiqa     -> NIQE    (downloads weights on first use: needs internet)
Metrics that cannot be computed are reported as 'n/a', never guessed.

File matching: an output file matches a ground-truth file when their names are equal after removing
anything from '_enhanced' onwards (so '22_enhanced_rq0.95.png' matches '22.png').
"""
import os
import csv
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from retinex_v2 import psnr, ssim, find_images


def key(path):
    s = os.path.splitext(os.path.basename(path))[0]
    return s.split("_enhanced")[0]


def load(path):
    a = np.array(Image.open(path).convert("RGB"))
    return torch.from_numpy(a).permute(2, 0, 1).float()[None] / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="method", help="label used in the results table")
    ap.add_argument("--pred", required=True, help="folder with enhanced images")
    ap.add_argument("--gt", default=None, help="folder with ground-truth normal-light images (paired sets)")
    ap.add_argument("--niqe", action="store_true", help="also compute NIQE (no ground truth needed)")
    ap.add_argument("--csv", default="results_table.csv", help="results are appended to this file")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    preds = {key(p): p for p in find_images(a.pred)}
    print(f"{len(preds)} predicted image(s) in {a.pred}")
    row = {"method": a.name, "n": len(preds), "PSNR": "n/a", "SSIM": "n/a", "LPIPS": "n/a", "NIQE": "n/a"}

    if a.gt:
        gts = {key(p): p for p in find_images(a.gt)}
        common = sorted(set(preds) & set(gts))
        print(f"{len(common)} matching pair(s) with ground truth")
        if not common:
            print("No names match. Check file names in both folders.")
        else:
            lp = None
            try:
                import lpips
                lp = lpips.LPIPS(net="alex").to(dev).eval()
            except Exception as e:
                print("LPIPS not available:", type(e).__name__, "- pip install lpips (needs internet)")
            P, S, L = [], [], []
            for k in common:
                x, y = load(preds[k]).to(dev), load(gts[k]).to(dev)
                if x.shape != y.shape:
                    x = F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)
                P.append(psnr(x, y)); S.append(ssim(x, y))
                if lp is not None:
                    with torch.no_grad():
                        L.append(lp(x * 2 - 1, y * 2 - 1).item())
            row["n"] = len(common)
            row["PSNR"], row["SSIM"] = f"{np.mean(P):.3f}", f"{np.mean(S):.4f}"
            if L:
                row["LPIPS"] = f"{np.mean(L):.4f}"

    if a.niqe:
        try:
            import pyiqa
            m = pyiqa.create_metric("niqe", device=dev)
            vals = []
            for p in preds.values():
                vals.append(float(m(load(p).to(dev))))
            row["NIQE"] = f"{np.mean(vals):.3f}"
        except Exception as e:
            print("NIQE not available:", type(e).__name__, "- pip install pyiqa (needs internet)")

    print("\n" + "  ".join(f"{k}={v}" for k, v in row.items()))
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print("appended to", a.csv, "(PSNR/SSIM higher is better; LPIPS and NIQE lower is better)")


if __name__ == "__main__":
    main()
