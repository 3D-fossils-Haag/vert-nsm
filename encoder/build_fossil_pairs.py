"""Build (fossil surface points -> intact latent) training pairs for the encoder.

For each fossil of a training-split specimen: surface points sampled on the fossil and normalized
the way SDFSamples normalizes an input mesh at inference (its own vertex mean and max radius), a
'broken' flag per point (from its segmentation), and the latent the decoder learned for the
intact specimen. Train with: python encoder/train_encoder.py --fossil_pairs <out>

    python encoder/build_fossil_pairs.py \
        --config run_v72/model_params_config.json \
        --latent_codes run_v72/latent_codes/2500.pth \
        --fossils fossilized perturbed/aligned_mw_lms_per_foss_cover/models --broken fossilized_broken \
        --out encoder/data/fossil_pairs.pt
        
"""

import os
import sys
import glob
import argparse

import numpy as np
import pyvista as pv
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from NSM.helper_funcs import load_config
from NSM.fossils import load_broken_seg


def sample_surface(mesh, n, rng):
    """n points spread evenly over the surface (area-weighted triangles, barycentric)."""
    mesh = mesh.extract_surface(algorithm=None).triangulate()
    v = np.asarray(mesh.points, float)
    f = mesh.faces.reshape(-1, 4)[:, 1:]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    return (1 - r1) * a[t] + r1 * (1 - r2) * b[t] + r1 * r2 * c[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="run_v72/model_params_config.json")
    ap.add_argument("--latent_codes", default="run_v72/latent_codes/2500.pth")
    ap.add_argument("--fossils", nargs="+", default=["fossilized"],
                    help="folders of <name>_fossil*.vtk (e.g. fossilized and a MorphoWeave-aligned models folder)")
    ap.add_argument("--broken", default="fossilized_broken",
                    help="folder of <fossil name>.seg.nrrd ('broken' segment); else the mesh's 'broken' labels")
    ap.add_argument("--out", default="encoder/data/fossil_pairs.pt")
    ap.add_argument("--n_surface", type=int, default=10000, help="surface points stored per fossil")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    config = load_config(args.config)
    latents = torch.load(args.latent_codes, map_location="cpu", weights_only=True)["latent_codes"]["weight"].detach().cpu()
    train_paths = config["list_mesh_paths"]
    if len(train_paths) != len(latents):
        sys.exit(f"{len(latents)} latents but {len(train_paths)} training meshes in the config: "
                 "can't tell which latent belongs to which specimen")
    index = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(train_paths)}   # training split only

    points, broken, latent_idx, names = [], [], [], []
    skipped = 0
    for path in sorted(p for d in args.fossils for p in glob.glob(os.path.join(d, "*.vtk"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        i = index.get(stem.split("_fossil")[0])
        if i is None:                               # not a training specimen (val/test): never trained on
            skipped += 1
            continue
        mesh = pv.read(path)
        v = np.asarray(mesh.points, float)
        center = v.mean(0)                          # as get_pts_center_and_scale(scale_method="max_rad")
        radius = np.linalg.norm(v - center, axis=1).max()
        pts = sample_surface(mesh, args.n_surface, rng)
        seg = os.path.join(args.broken, stem + ".seg.nrrd") if args.broken else None
        if seg and os.path.exists(seg):
            b = load_broken_seg(seg, pts).astype(bool)
        elif "broken" in mesh.point_data:           # nearest vertex label
            from scipy.spatial import cKDTree
            b = np.asarray(mesh.point_data["broken"]).astype(bool)[cKDTree(v).query(pts)[1]]
        else:
            b = np.zeros(len(pts), bool)
            print(f"\033[33mwarn  {stem}: no broken labels\033[0m")
        points.append(torch.from_numpy(((pts - center) / radius).astype(np.float32)))
        broken.append(torch.from_numpy(b))
        latent_idx.append(i)
        names.append(stem)
        print(f"ok    {stem}: latent {i}, broken {100 * b.mean():.0f}% of surface")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"points": points, "broken": broken,
                "latents": latents[latent_idx].float(), "latent_idx": torch.tensor(latent_idx),
                "names": names,
                "meta": {"config": args.config, "latent_codes": args.latent_codes,
                         "fossils": args.fossils, "n_surface": args.n_surface}}, args.out)
    print(f"Saved {len(points)} fossil pairs -> {args.out} ({skipped} fossils of non-training specimens skipped)")


if __name__ == "__main__":
    main()