"""
train_encoder.py: train the PointNet encoder to predict DeepSDF latents from partial surface points.

    python encoder/train_encoder.py --data encoder/data/latent_surface_dataset.pt \
        --out encoder/checkpoints/encoder.pt                                   # modern crops only
    python encoder/train_encoder.py --data encoder/data/latent_surface_dataset.pt \
        --fossil_pairs encoder/data/fossil_pairs.pt \
        --out encoder/checkpoints/encoder_fossil.pt                             # + fossil pairs
    python encoder/train_encoder.py --data ... --no_renorm --no_jitter          # previous behaviour

Run from the repo root. Inputs, mixed in every epoch:
  - modern shapes (generate_latent_dataset.py): decoder surface points, randomly cropped
  - synthetic fossils (build_fossil_pairs.py, optional): fossil surface points paired with the
    intact specimen's latent; --p_fossil of samples, --p_mask of those with broken surface left out

Inputs are normalized in their own frame (centre and max radius, as SDFSamples does with a mesh at
inference) and get a small random pose error, like alignment leaves. Validation is split by
specimen; the checkpoint with the best masked-fossil loss is kept (modern loss without fossils).
"""
import os
import sys
import time
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch.utils.data import ConcatDataset, Dataset, DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from encoder.pointnet_encoder import PointNetEncoder


def random_crop(pts, min_keep=0.4, max_keep=0.85):
    """Simulate a partial scan by slicing off a slab along a random direction."""
    n = pts.shape[0]
    d = torch.randn(3)
    d = d / (d.norm() + 1e-8)
    proj = pts @ d
    keep_frac = float(np.random.uniform(min_keep, max_keep))
    k = max(int(n * keep_frac), 32)
    idx = torch.topk(proj, k, largest=bool(np.random.rand() < 0.5)).indices
    return pts[idx]


def resample(pts, n_points):
    """Sample exactly n_points (with replacement if the cloud is smaller)."""
    n = pts.shape[0]
    replace = n < n_points
    idx = np.random.choice(n, n_points, replace=replace)
    return pts[idx]


def renormalize(pts):
    """Centre on the mean and scale by the max radius, like SDFSamples does with the input mesh."""
    pts = pts - pts.mean(0)
    return pts / (pts.norm(dim=1).max() + 1e-8)


def pose_error(pts, max_deg=5.0, shift=0.02, log_scale=0.03):
    """Small random rotation, shift and scale, like the error left by alignment."""
    axis = np.random.randn(3)
    rot = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(np.random.uniform(0, max_deg)))
    R = torch.tensor(rot.as_matrix(), dtype=pts.dtype)
    t = torch.randn(3, dtype=pts.dtype) * shift
    s = float(np.exp(np.random.uniform(-log_scale, log_scale)))
    return s * pts @ R.T + t


class SurfaceLatentDataset(Dataset):
    """Modern shapes: surface points of the full shape, randomly cropped."""

    def __init__(self, points, latents, n_points=2048, augment=True,
                 p_crop=0.6, noise_std=0.005, renorm=True, jitter=True):
        self.points = points
        self.latents = latents
        self.n_points = n_points
        self.augment = augment
        self.p_crop = p_crop
        self.noise_std = noise_std
        self.renorm = renorm
        self.jitter = jitter

    def __len__(self):
        return len(self.points)

    def __getitem__(self, i):
        pts = self.points[i]
        cropped = self.augment and np.random.rand() < self.p_crop
        if cropped:
            pts = random_crop(pts)
            if self.renorm:                         # a crop is a partial input: its own frame
                pts = renormalize(pts)
        pts = resample(pts, self.n_points)
        if self.augment and self.jitter:
            pts = pose_error(pts)
        if self.augment and self.noise_std > 0:
            pts = pts + torch.randn_like(pts) * self.noise_std
        return pts, self.latents[i]


class FossilLatentDataset(Dataset):
    """Synthetic fossils paired with their intact specimen's latent (already in their own frame).
    With p_mask, broken surface is left out, as in _nobroken (masked) shape completion runs."""

    def __init__(self, points, broken, latents, n_points=2048, augment=True,
                 p_mask=0.5, noise_std=0.005, jitter=True):
        self.points = points
        self.broken = broken
        self.latents = latents
        self.n_points = n_points
        self.augment = augment
        self.p_mask = p_mask
        self.noise_std = noise_std
        self.jitter = jitter

    def __len__(self):
        return len(self.points)

    def __getitem__(self, i):
        pts = self.points[i]
        keep = ~self.broken[i]
        masked = (np.random.rand() < self.p_mask) if self.augment else self.p_mask >= 0.5
        if masked and keep.sum() >= 32:             # no renormalizing: at inference the whole fossil sets
            pts = pts[keep]                         # the frame, then broken samples are dropped
        pts = resample(pts, self.n_points)
        if self.augment and self.jitter:
            pts = pose_error(pts)
        if self.augment and self.noise_std > 0:
            pts = pts + torch.randn_like(pts) * self.noise_std
        return pts, self.latents[i]


def latent_loss(pred, target):
    mse = F.mse_loss(pred, target)
    cos = (1 - F.cosine_similarity(pred, target, dim=1)).mean()
    return mse + 0.1 * cos, mse, cos


def run_epoch(model, loader, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    tot, tot_mse, tot_cos, nb = 0.0, 0.0, 0.0, 0
    for pts, tgt in loader:
        pts, tgt = pts.to(device), tgt.to(device)
        with torch.set_grad_enabled(train):
            pred = model(pts)
            loss, mse, cos = latent_loss(pred, tgt)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        tot += loss.item(); tot_mse += mse.item(); tot_cos += cos.item(); nb += 1
    return tot / nb, tot_mse / nb, tot_cos / nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="encoder/data/latent_surface_dataset.pt")
    ap.add_argument("--fossil_pairs", default=None, help="build_fossil_pairs.py output (None = modern crops only)")
    ap.add_argument("--p_fossil", type=float, default=0.6, help="share of training samples that are fossils")
    ap.add_argument("--p_mask", type=float, default=0.5, help="share of fossil samples with broken surface left out")
    ap.add_argument("--no_renorm", action="store_true", help="old behaviour: crops keep the full shape's frame")
    ap.add_argument("--no_jitter", action="store_true", help="no random pose error")
    ap.add_argument("--out", default="encoder/checkpoints/encoder.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--n_points", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    renorm, jitter = not args.no_renorm, not args.no_jitter

    payload = torch.load(args.data)
    points, latents = payload["points"], payload["latents"]
    latent_size = latents.shape[1]
    n = len(points)
    shape_ids = np.asarray(payload.get("meta", {}).get("kept_idx", range(n)))   # latent index of each shape
    print(f"Loaded {n} shapes, latent_size={latent_size}")

    # Validation by specimen: a specimen's fossil goes to the same side as its modern shape
    perm = np.random.permutation(n)
    n_val = max(1, int(n * args.val_frac))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    val_ids = set(shape_ids[val_idx].tolist())
    tr = SurfaceLatentDataset([points[i] for i in tr_idx], latents[tr_idx],
                              n_points=args.n_points, augment=True, renorm=renorm, jitter=jitter)
    va = SurfaceLatentDataset([points[i] for i in val_idx], latents[val_idx],
                              n_points=args.n_points, augment=False)
    va_loaders = {"modern": DataLoader(va, batch_size=args.batch_size, shuffle=False)}
    tr_set, weights = tr, None

    if args.fossil_pairs:
        fp = torch.load(args.fossil_pairs)
        ids = fp["latent_idx"].tolist()
        f_tr = [k for k, i in enumerate(ids) if i not in val_ids]
        f_va = [k for k, i in enumerate(ids) if i in val_ids]
        sub = lambda ks: ([fp["points"][k] for k in ks], [fp["broken"][k] for k in ks], fp["latents"][ks])
        ftr = FossilLatentDataset(*sub(f_tr), n_points=args.n_points, augment=True, p_mask=args.p_mask, jitter=jitter)
        tr_set = ConcatDataset([tr, ftr])
        # p_fossil of the draws are fossils, the rest modern crops
        weights = torch.cat([torch.full((len(tr),), (1 - args.p_fossil) / len(tr)),
                             torch.full((len(ftr),), args.p_fossil / max(len(ftr), 1))])
        for name, p_mask in (("fossil", 0.0), ("fossil_masked", 1.0)):
            fva = FossilLatentDataset(*sub(f_va), n_points=args.n_points, augment=False, p_mask=p_mask)
            if len(fva):
                va_loaders[name] = DataLoader(fva, batch_size=args.batch_size, shuffle=False)
        print(f"Fossil pairs: {len(f_tr)} train, {len(f_va)} val (p_fossil {args.p_fossil}, p_mask {args.p_mask})")

    sampler = WeightedRandomSampler(weights, num_samples=len(tr_set), replacement=True) if weights is not None else None
    tr_loader = DataLoader(tr_set, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=False)

    model = PointNetEncoder(latent_size=latent_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pick = "fossil_masked" if "fossil_masked" in va_loaders else "modern"   # best checkpoint: closest to the real task
    best = float("inf")
    t0 = time.time()
    for ep in range(args.epochs):
        tl, tmse, tcos = run_epoch(model, tr_loader, device, opt)
        vals = {k: run_epoch(model, ld, device, None)[0] for k, ld in va_loaders.items()}
        sched.step()
        if vals[pick] < best:
            best = vals[pick]
            torch.save({"model": model.state_dict(),
                        "latent_size": latent_size,
                        "n_points": args.n_points,
                        "train_args": vars(args)}, args.out)
        if ep % 10 == 0 or ep == args.epochs - 1:
            v = "  ".join(f"{k} {x:.4f}" for k, x in vals.items())
            print(f"ep {ep:3d} | train {tl:.4f} (mse {tmse:.4f} cos {tcos:.4f}) "
                  f"| val {v} | best {pick} {best:.4f} | {time.time()-t0:.0f}s")
    print(f"Done. Best val {pick} {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()