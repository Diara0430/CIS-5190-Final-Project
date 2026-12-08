"""Local-only ablations. Never submit this script to the leaderboard."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from model import Model, VARIANTS, gps_from_scores, M_LAT, M_LON
from preprocess import read_records, prepare_data


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.digest()


def audit(gallery_csv, val_csv, expected_n):
    gallery = read_records(gallery_csv)
    val = read_records(val_csv)
    if len(gallery) != expected_n:
        raise ValueError(f"Gallery manifest must describe exactly {expected_n} checkpoint photos")
    g = {sha256(p) for p, _, _ in gallery}
    overlaps = [p for p, _, _ in val if sha256(p) in g]
    if overlaps:
        raise ValueError(f"Validation leakage: {len(overlaps)} exact image matches; e.g. {overlaps[0]}")
    print("Exact-file hash audit passed. Near duplicates and session overlap still require review.")


def haversine(p, y):
    p, y = np.radians(p), np.radians(y)
    dlat, dlon = (p - y).T
    a = np.sin(dlat/2)**2 + np.cos(p[:,0])*np.cos(y[:,0])*np.sin(dlon/2)**2
    return 2*6371000*np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def self_test():
    ll = torch.tensor([[39.95, -75.19], [39.95, -75.19],
                       [39.95, -75.19+3/M_LON], [39.95, -75.19+80/M_LON]], dtype=torch.float64)
    scores = torch.tensor([[.95,.93,.90,.70],[.55,.56,.58,.98]])
    for variant in VARIANTS:
        p = gps_from_scores(scores, ll, variant)
        assert p.shape == (2,2) and torch.isfinite(p).all(), variant
        assert abs(float(p[0,1] - ll[0,1]))*M_LON <= 3.01, variant
        assert abs(float(p[1,1] - ll[3,1]))*M_LON < 0.01, variant
        singleton = gps_from_scores(torch.ones(1,1), ll[:1], variant)
        assert torch.allclose(singleton, ll[:1], atol=1e-10, rtol=0), variant
    print("Synthetic smoke tests passed for all variants.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights")
    parser.add_argument("--csv")
    parser.add_argument("--gallery-csv", help="Exact manifest of the 2254 checkpoint images")
    parser.add_argument("--fresh-session", action="store_true",
                        help="Assert validation photos were freshly collected and excluded from checkpoint")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--self-test", action="store_true")
    a = parser.parse_args()
    self_test()
    if a.self_test:
        return
    if not a.weights or not Path(a.weights).is_file() or not a.csv:
        parser.error("--weights must exist and --csv is required")
    if not a.gallery_csv and not a.fresh_session:
        parser.error("Provide --gallery-csv or --fresh-session; validation must be independent")
    if a.batch_size < 1:
        parser.error("--batch-size must be positive")
    model = Model(weights_path=a.weights, device=a.device)
    if not torch.isfinite(model.gallery_ll).all() or not torch.any(model.gallery_ll):
        raise ValueError("Invalid gallery labels")
    if a.gallery_csv:
        audit(a.gallery_csv, a.csv, len(model.gallery_ll))
    else:
        print("WARNING: independent fresh capture asserted by user; no manifest/hash audit.")
    X, y = prepare_data(a.csv)
    if not torch.isfinite(y).all() or not torch.all(y.abs().sum(dim=1) > 0):
        raise ValueError("Validation requires real nonzero GPS labels")
    if a.device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    scores = []
    with torch.no_grad():
        for i in range(0, len(X), a.batch_size):
            scores.append(model.score_gallery(X[i:i+a.batch_size].to(a.device)).cpu())
    if a.device == "cuda":
        torch.cuda.synchronize()
    scores = torch.cat(scores)
    print(f"Shared descriptor+retrieval time: {time.perf_counter()-start:.3f}s for {len(X)} images")
    ll = model.gallery_ll.cpu()
    print(f"Exact cleaned GPS groups: {len(torch.unique(ll, dim=0))}/{len(ll)}")
    print("variant          mean_m   median_m      p90_m      max_m")
    for variant in VARIANTS:
        p = torch.cat([gps_from_scores(s, ll, variant) for s in scores.split(32)]).numpy()
        err = haversine(p, y.numpy())
        print(f"{variant:12s} {err.mean():10.3f} {np.median(err):10.3f} {np.percentile(err,90):10.3f} {err.max():10.3f}")
    print("Select a variant using independent development data; verify on a separate holdout and CPU.")


if __name__ == "__main__":
    main()
