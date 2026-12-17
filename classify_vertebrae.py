"""
Classify vertebrae by nearest-neighbour retrieval in NSM latent space.

Each mesh is encoded (PCA-initialized latent optimization), compared by cosine
similarity to the training latents, and its top-5 nearest training vertebrae are
reported with their species, genus, and position. If the mesh's own labels can be
parsed from its filename, matches against those labels are also scored.

The model is chosen by --run_name (e.g. run_v72 = baseline, run_v73c = contrastive,
run_v73h = hierarchy).

ARGUMENTS:
    --run_name TEXT
        Training run directory with model/, latent_codes/, and model_params_config.json.
        Default: run_v72

    --checkpoint TEXT
        Checkpoint epoch to load. If not found, the script stops and lists the
        checkpoints in run_name/model/.
        Default: 2500

    --mesh_source {train,val,test,random,single,shape_completion,folder}
        train/val/test: all meshes in that split of model_params_config.json.
        random: --n_meshes random meshes from the test split.
        single: one mesh via --mesh_file.
        shape_completion: VTKs under --shape_completion_dir (optionally one mesh's
        subfolder via --mesh_file).
        folder: all .vtk/.ply meshes in --mesh_dir.
        Default: random

    --mesh_dir TEXT          Folder of meshes (--mesh_source folder).
    --mesh_file TEXT         One mesh (single) or one shape-completion subfolder.
    --shape_completion_dir   Root of shape completion results. Default: shape_completion/predictions/
    --n_meshes INT or "all"  Number of meshes for random/shape_completion/folder. Default: 5

    --position_mode {categorical,normalized}
        categorical: position matches if the vertebra label (e.g. T3) is identical.
        normalized: position matches if, within the same region, the normalized
        position (vtk_name_to_mapping_v2.csv) differs by at most one vertebra.
        Default: normalized

    --suffix TEXT    Optional suffix for output names (added with a leading _). Default: None
    --save_vtk       Reconstruct and save each decoded latent as a VTK. Default: off
    --save_plots     Save PCA and t-SNE plots of each mesh among the training latents. Default: off

OUTPUT:
    run_name/classify_vertebrae/results/summary_<position_mode>_<source>[_<suffix>].csv
    (<source> = --mesh_dir folder name for folder, mesh filename for single, else mesh_source)
    With --save_vtk / --save_plots, per-mesh outputs go to
    run_name/classify_vertebrae/predictions_<position_mode>_<source>[_<suffix>]/<mesh>/.
    One row per mesh with, for ranks 1-5, the neighbour's name, cosine distance,
    species, genus, and position. For meshes with known labels (every source except
    folder), the mesh's own labels and species/genus/position match flags are added.
    --position_mode only affects this scoring.

EXAMPLES:
    python classify_vertebrae.py --run_name run_v72 --mesh_source test --n_meshes all
    python classify_vertebrae.py --run_name run_v73c --mesh_source test --position_mode categorical
    python classify_vertebrae.py --run_name run_v72 --mesh_source folder --mesh_dir path/to/models --n_meshes all
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from NSM.helper_funcs import (convert_ply_to_vtk, load_config, load_model_and_latents,
                              parse_labels_from_filepaths, find_shape_completion_files)
from NSM.mesh import create_mesh
from NSM.optimization import get_top_k_pcs, optimize_latent, build_sdf_dataset
from NSM.plotting import plot_predictions
from hierarchy.taxonomy import parse_taxonomy_from_filename
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

TOP_K = 5

def parse_args():
    p = argparse.ArgumentParser(description="NSM vertebra classification by nearest-neighbour retrieval")
    p.add_argument("--run_name", default="run_v72")
    p.add_argument("--checkpoint", default="2500")
    p.add_argument("--mesh_source", default="random",
                   choices=["train", "val", "test", "random", "single", "shape_completion", "folder"])
    p.add_argument("--mesh_dir", default=None)
    p.add_argument("--mesh_file", default=None)
    p.add_argument("--shape_completion_dir", default="shape_completion/predictions/")
    p.add_argument("--n_meshes", type=lambda x: None if x.lower() == "all" else int(x), default=5)
    p.add_argument("--position_mode", choices=["categorical", "normalized"], default="normalized")
    p.add_argument("--suffix", default=None)
    p.add_argument("--save_vtk", action="store_true")
    p.add_argument("--save_plots", action="store_true")
    return p.parse_args()

def resolve_mesh_paths(args, config):
    n = args.n_meshes
    splits = {"train": "list_mesh_paths", "val": "val_paths", "test": "test_paths"}
    if args.mesh_source in splits:
        return config[splits[args.mesh_source]]
    if args.mesh_source == "random":
        paths = config.get("test_paths", config["list_mesh_paths"])
        return paths if n is None else random.sample(paths, min(n, len(paths)))
    if args.mesh_source == "single":
        if not args.mesh_file:
            raise SystemExit("--mesh_source single requires --mesh_file")
        all_paths = sum((config[k] for k in splits.values() if k in config), [])
        return [next((p for p in all_paths if os.path.basename(p) == args.mesh_file), args.mesh_file)]
    if args.mesh_source == "shape_completion":
        d = args.shape_completion_dir
        if args.mesh_file:
            d = os.path.join(d, os.path.splitext(args.mesh_file)[0])
        paths = find_shape_completion_files(d)
        return paths if n is None or len(paths) <= n else random.sample(paths, n)
    if args.mesh_source == "folder":
        if not args.mesh_dir:
            raise SystemExit("--mesh_source folder requires --mesh_dir")
        files = sorted(os.listdir(args.mesh_dir))
        vtks = {os.path.splitext(f)[0] for f in files if f.lower().endswith(".vtk")}
        # take .vtk; take .ply only if there is no .vtk of the same name
        paths = [os.path.join(args.mesh_dir, f) for f in files
                 if f.lower().endswith(".vtk") or (f.lower().endswith(".ply") and os.path.splitext(f)[0] not in vtks)]
        return paths if n is None or len(paths) <= n else random.sample(paths, n)

def main():
    args = parse_args()
    run_dir, ckpt = args.run_name, args.checkpoint

    # Model and latents
    config = load_config(config_path=f"{run_dir}/model_params_config.json")
    device = config.get("device", "cuda:0")
    model_path, lc_path = f"{run_dir}/model/{ckpt}.pth", f"{run_dir}/latent_codes/{ckpt}.pth"
    if not (os.path.exists(model_path) and os.path.exists(lc_path)):
        model_dir = f"{run_dir}/model"
        found = sorted(os.listdir(model_dir)) if os.path.isdir(model_dir) else []
        raise SystemExit(f"Checkpoint {ckpt} not found ({model_path} / {lc_path}).\n"
                         f"Found in {model_dir}: {found}\nSpecify one with --checkpoint.")
    model, _, latent_codes = load_model_and_latents(model_path, lc_path, config, device)
    mean_latent = latent_codes.mean(dim=0, keepdim=True)
    _, top_k_reg = get_top_k_pcs(latent_codes, threshold=0.95)
    train_latents = latent_codes.detach().to(device).float()
    train_files = [os.path.basename(p) for p in config["list_mesh_paths"]]

    # Score matches only for meshes with known labels (not new/out-of-distribution folders)
    score = args.mesh_source != "folder"

    # Normalized positions (only when scoring with --position_mode normalized)
    norm_pos, step = {}, None
    if score and args.position_mode == "normalized":
        csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vtk_name_to_mapping_v2.csv")
        if not os.path.exists(csv):
            raise SystemExit(f"--position_mode normalized needs {csv}")
        df = pd.read_csv(csv)
        norm_pos = dict(zip(df["vtk_name"], df["normalized_position"]))
        step = (1.0 / df["Total Vert"]).mean()   # one vertebra in normalized units

    # Meshes and outputs
    mesh_paths = resolve_mesh_paths(args, config)

    # Config paths may come from another machine: fall back to <mesh_dir or vertebrae_meshes>/<filename>
    local_dir = args.mesh_dir or "vertebrae_meshes"
    mesh_paths = [p if os.path.exists(p) else os.path.join(local_dir, os.path.basename(p)) for p in mesh_paths]
    missing = [p for p in mesh_paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} mesh(es) not found, e.g. {missing[0]}")

    print(f"Classifying {len(mesh_paths)} meshes")
    if not mesh_paths:
        raise SystemExit("No meshes found. Check --mesh_dir / --mesh_source.")
    if args.mesh_source == "folder":
        d = os.path.normpath(args.mesh_dir)
        src = os.path.basename(os.path.dirname(d)) if os.path.basename(d) == "models" else os.path.basename(d)
    elif args.mesh_source == "single":
        src = os.path.splitext(os.path.basename(args.mesh_file))[0]
    else:
        src = args.mesh_source
    sfx = f"_{args.suffix}" if args.suffix else ""
    name = f"{args.position_mode}_{src}{sfx}".replace(" ", "_")   # source: folder name (folder), mesh filename (single), else mesh_source
    results_dir = f"{run_dir}/classify_vertebrae/results"
    os.makedirs(results_dir, exist_ok=True)
    out_csv = os.path.join(results_dir, f"summary_{name}.csv")

    # PCA for plots is fit once on the training latents
    if args.save_plots:
        train_np = latent_codes.detach().cpu().numpy()
        pca = PCA(n_components=2)
        pca_coords = pca.fit_transform(train_np)

    rows = []
    for mesh_path in mesh_paths:
        if mesh_path.lower().endswith(".ply"):
            _, mesh_path = convert_ply_to_vtk(mesh_path)
        mesh_name = os.path.basename(mesh_path)
        out_dir = f"{run_dir}/classify_vertebrae/predictions_{name}/{os.path.splitext(mesh_name)[0]}"

        # Encode
        points, sdf_vals, _, _ = build_sdf_dataset(mesh_path, config, config["n_pts_per_object"], device=device)
        latent = optimize_latent(model, points, sdf_vals, config["latent_size"], top_k_reg,
                                 mean_latent, latent_codes, device=device)

        # Nearest training latents by cosine similarity
        with torch.no_grad():
            sims = F.cosine_similarity(latent.float().to(device), train_latents)
            top = torch.argsort(sims, descending=True)[:TOP_K].cpu().numpy()
            dists = (1 - sims[top]).cpu().numpy()

        # One row per mesh: neighbours (and, for meshes with known labels, match scoring)
        row = {"mesh": mesh_name}
        if score:
            parsed, _ = parse_labels_from_filepaths([mesh_name])
            gt_species, gt_pos = parsed[0]
            gt_genus = (parse_taxonomy_from_filename(mesh_name) or {}).get("genus")
            gt_norm = norm_pos.get(mesh_name)
            row.update({"gt_species": gt_species, "gt_genus": gt_genus, "gt_position": gt_pos})
        for rank, (i, dist) in enumerate(zip(top, dists), start=1):
            nb = train_files[i]
            parsed, _ = parse_labels_from_filepaths([nb])
            sp, po = parsed[0]
            ge = (parse_taxonomy_from_filename(nb) or {}).get("genus")
            row.update({f"top{rank}_name": nb, f"top{rank}_distance": float(dist),
                        f"top{rank}_species": sp, f"top{rank}_genus": ge, f"top{rank}_position": po})
            if not score:
                continue

            # Position match: categorical = same label; normalized = same region and within one vertebra
            pos_ok, pos_err = "no", None
            if gt_pos and po:
                if args.position_mode == "categorical":
                    pos_ok = "yes" if gt_pos == po else "no"
                else:
                    nb_norm = norm_pos.get(nb)
                    if gt_pos[0].lower() == po[0].lower() and gt_norm is not None and nb_norm is not None:
                        pos_err = abs(gt_norm - nb_norm)
                        pos_ok = "yes" if pos_err <= step else "no"
                    else:
                        pos_err = "NA_region_mismatch"
            row.update({f"top{rank}_species_match": "yes" if gt_species and sp == gt_species else "no",
                        f"top{rank}_genus_match": "yes" if gt_genus and ge == gt_genus else "no",
                        f"top{rank}_position_match": pos_ok})
            if args.position_mode == "normalized":
                row[f"top{rank}_norm_abs_error"] = pos_err
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)   # saved after each mesh

        if args.save_vtk or args.save_plots:
            os.makedirs(out_dir, exist_ok=True)

        # Optional decoded mesh
        if args.save_vtk:
            mesh_out = create_mesh(decoder=model, latent_vector=latent, n_pts_per_axis=256,
                                   voxel_origin=(-1.0, -1.0, -1.0), voxel_size=2.0 / 255,
                                   path_original_mesh=None, offset=np.zeros(3), scale=1.0,
                                   icp_transform=None, objects=1, verbose=False, device=device)
            mesh_out = mesh_out[0] if isinstance(mesh_out, list) else mesh_out
            mesh_out.save(os.path.join(out_dir, f"{os.path.splitext(mesh_name)[0]}_decoded.vtk"))

        # Optional PCA and t-SNE plots of the mesh among the training latents
        if args.save_plots:
            latent_np = latent.detach().cpu().numpy()
            plot_predictions(pca_coords, top, pca_coords[top], pca.transform(latent_np)[0],
                             train_files, out_dir, out_fn="latent_space_pca.png")
            tsne_coords = TSNE(n_components=2, perplexity=30, learning_rate=200,
                               random_state=42).fit_transform(np.vstack([train_np, latent_np]))
            plot_predictions(tsne_coords[:-1], top, tsne_coords[:-1][top], tsne_coords[-1],
                             train_files, out_dir, out_fn="latent_space_tsne.png")

    print(f"Saved summary: {out_csv}")

if __name__ == "__main__":
    main()