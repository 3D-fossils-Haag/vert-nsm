# Fine-tune parameters for shape completion of partial vertebrae
# Use partial vertebrae dataset made with create_partial_meshes.py for validation against ground truth meshes

import os
import glob
import torch
import numpy as np
import pandas as pd
import json
import sys
import pyvista as pv
import pymskt.mesh.meshes as meshes
import vtk
import random
from NSM.helper_funcs import load_config, load_model_and_latents, convert_ply_to_vtk, fixed_point_coords, safe_load_mesh_scalars 
from NSM.optimization import normalize_mesh, get_norm_params, encode_latent, encode_latent_pointnet, reconstruct_mesh_from_latent, build_sdf_dataset, optimize_latent_partial
from NSM.evaluation import strip_partial_mesh_name, build_partial_gt_mesh_pairs, uniform_surface_sample, chamfer_distance, load_best_cfg_from_csv, region_errors
from NSM.alignment import undo_pose_error
# Monkey Patch into pymskt.mesh.meshes.Mesh
meshes.Mesh.load_mesh_scalars = safe_load_mesh_scalars
meshes.Mesh.point_coords = property(fixed_point_coords)
import time

# Define training directory
TRAIN_DIR = "run_v72" # TO DO: Choose training directory containing model ckpt and latent codes
CKPT = '2500' # TO DO: Choose the ckpt value you want to analyze results for
LC_PATH =  TRAIN_DIR + '/latent_codes' + '/' + CKPT + '.pth'
MODEL_PATH = TRAIN_DIR +  '/model' + '/' + CKPT + '.pth'

# --- Experiments (turn on at most one) --- #

# Downsample experiment: every model is scored on one common set of meshes,
# using the partials generated once for run_v72
downsample_experiment = False  # TO DO: Set to True if running for downsample experiment
MESH_LIST = "common_eval_meshes.json" if downsample_experiment else None
PARTIAL_DIR = "run_v72" if downsample_experiment else TRAIN_DIR
tag = "_common" if downsample_experiment else ""

# Out-of-distribution experiment: score partials of specimens not in the model data,
# paired with their ground truths by create_partial_meshes.py's summary
ood_experiment = True   # TO DO: Set to True if running for out-of-distribution specimens
OOD_DIR = "ood_data/lizard/eublepharidae_coleonyx_elegans_uf11258_aligned_mw_lms"   # TO DO: folder with partial/partial_meshing_summary.json
OOD_SUMMARY = os.path.join(OOD_DIR, "partial", "partial_meshing_summary.json") if ood_experiment else None
if ood_experiment:
    tag = "_ood_" + os.path.basename(OOD_DIR.rstrip("/"))

# Fossil experiment: score synthetic fossils (perturbed, aligned) against their intact meshes
fossil_experiment = False   # TO DO: Set to True if running for synthetic fossils
FOSSIL_DIR = "perturbed/aligned_mw_surf_per_foss_cover/models" if fossil_experiment else None   # TO DO: fossil folder
LABEL_DIR = "fossilized"   # TO DO: unperturbed raw fossils (carry 'broken' labels; reference for removing alignment error)
GRID_RUN = "fine_tuning_encoder_perturbed_aligned_mw_surf_per_foss_cover_models_pose/train"   # TO DO: grid search run to take best_cfg from

assert sum([downsample_experiment, ood_experiment, fossil_experiment]) <= 1, "Turn on only one experiment"
# --- #

# Build other paths
val_sum_fn = PARTIAL_DIR + "/shape_completion/meshes/partial_meshing_summary.json"
LOAD_BEST_CFG_FROM_CSV = True
split = "test"  # TO DO: Which dataset split to use - "train", "val", or "test" (ignored for ood_experiment)
N_INF = "all"  # TO DO: Choose how many meshes to use for inference (or use "all" to run for all)
fast_mode = True  # TO DO: Use fast mode to encode via PointNet or using 2-phase latent optimization (slow)
BEST_CFG_CSV = TRAIN_DIR + "/shape_completion/" + (GRID_RUN if FOSSIL_DIR else "fine_tuning") + "/trial_scores.csv"
if fast_mode:
    encoder_path = TRAIN_DIR + "/encoder/checkpoints/encoder.pt"  # TO DO: Point to encoder ckpt
    if not FOSSIL_DIR:
        BEST_CFG_CSV = TRAIN_DIR + "/shape_completion/fine_tuning_encoder/trial_scores.csv"
    encoder_ckpt = os.path.abspath(encoder_path)
if FOSSIL_DIR:
    tag = "_" + FOSSIL_DIR.rstrip("/").replace("/", "_")

# Load model config
config = load_config(config_path=TRAIN_DIR + '/model_params_config.json')
device = config.get("device", "cuda:0")

# Load model and latent codes
model, latent_ckpt, latent_codes = load_model_and_latents(MODEL_PATH, LC_PATH, config, device)
mean_latent = latent_codes.mean(dim=0, keepdim=True)

# Load best optimization config from shape_completion_grid_search.py (or manually enter)
if LOAD_BEST_CFG_FROM_CSV:
    best_cfg = load_best_cfg_from_csv(BEST_CFG_CSV, fast_mode, device)
    cfg_source = f"CSV ({BEST_CFG_CSV})"

else:        # TO DO: Manually enter chosen vals
    if fast_mode:
        best_cfg = {"refine_iters": 200, # TO DO: Refine pointnet encoding with additional iterations (Ex: 300-500)
                    "top_k": 466,
                    "lr": 1e-3,
                    "lambda_reg": 1e-6,
                    "clamp": None,
                    "latent_std": torch.tensor(0.4401),
                    "sched_step": 300,
                    "sched_gamma": 0.9,
                    "batch_infer": 32768,
                    "gridN": 256}
    else:
        best_cfg = {"top_k": 466,
                    "iters1": 5000,
                    "iters2": 8000,
                    "lr1": 1e-4,
                    "lr2": 1e-4,
                    "lambda1": 1e-2,
                    "lambda2": 1e-7,
                    "clamp1": 1,
                    "clamp2": None,
                    "latent_std": torch.tensor(0.4401),
                    "sched_step": 800,
                    "sched_gamma1": 0.7,
                    "sched_gamma2": 0.9,
                    "batch_infer": 32768,
                    "gridN": 256}
    cfg_source = "Manual entry"
        
encoding_strategy = "PointNet encoder" if fast_mode else "2-phase latent optimization"
print(f"\n\nEncoding strategy : {encoding_strategy}")
print(f"Config source     : {cfg_source}")
print(f"Config values     :")
for k, v in best_cfg.items():
    print(f"  {k:<20} {v}")

# Build validation ground truth dataset
ds_split_keys = {"train": "list_mesh_paths", "val": "val_paths", "test": "test_paths"}
if OOD_SUMMARY:
    mesh_paths, mesh_names = [], set()
elif MESH_LIST:
    mesh_paths = json.load(open(MESH_LIST))
    print(f"\n\nUsing {len(mesh_paths)} meshes from {MESH_LIST}")
    mesh_names = {strip_partial_mesh_name(p) for p in mesh_paths}
else:
    split_key = ds_split_keys[split]
    mesh_paths = config[split_key]
    print(f"\n\nFound {len(mesh_paths)} meshes in config['{split_key}'] (split='{split}')")
    mesh_names = {strip_partial_mesh_name(p) for p in mesh_paths}

# Load partial meshing summary
# Find corresponding partial meshes to use for shape completion against ground truth meshes
if OOD_SUMMARY:
    # Pair each partial with its ground truth (skip meshes where no segment was removed)
    ood = json.load(open(OOD_SUMMARY))
    pairs = [(m["partial"], m["ground_truth"]) for m in ood["meshes"] if m["removed_segment_ids"]]
    print(f"\n\nFound {len(pairs)} out-of-distribution partial/ground-truth pairs in {OOD_SUMMARY}")
elif FOSSIL_DIR:
    # Pair "<name>_fossil*.vtk" with the intact "<name>" mesh in this split
    gt_paths = {os.path.splitext(os.path.basename(p))[0]: p.replace("/home/k.wolcott/", "/home/kaubricot/Downloads/")
                for p in mesh_paths}
    pairs = sorted((p, gt_paths[os.path.basename(p).split("_fossil")[0]])
                   for p in glob.glob(os.path.join(FOSSIL_DIR, "*.vtk"))
                   if os.path.basename(p).split("_fossil")[0] in gt_paths)
else:
    with open(val_sum_fn, "r") as f:
        partial_mesh_summary = json.load(f)
    pairs = build_partial_gt_mesh_pairs(partial_mesh_summary, mesh_names, MESH_LIST or split_key)

# Build outfpath
outfpath = TRAIN_DIR + '/shape_completion/evaluation/'
os.makedirs(outfpath, exist_ok=True)
mode_name = "encoder" if fast_mode else "2phase"
summary_df_fpath = outfpath + f"{mode_name}{'' if ood_experiment else '_' + split}{tag}_chamfer.csv"
COLS = ["mesh", "chamfer", "gt_path"]
if FOSSIL_DIR:
    COLS += ["intact_frac", "chamfer_intact", "l1_intact", "chamfer_filled", "l1_filled",
             "chamfer_shape", "intact_frac_shape", "chamfer_intact_shape", "l1_intact_shape", "chamfer_filled_shape", "l1_filled_shape"]
csv_file = open(summary_df_fpath, 'w', newline='')   # new file each run, rows appended below
csv_file.write(",".join(COLS) + "\n")
print(f"\nSaving results to: {summary_df_fpath}")

# Loop through meshes using best parameters from grid search
inf_subset = random.sample(pairs, N_INF) if N_INF != "all" else pairs
for i, (pm_path, gt_path) in enumerate(inf_subset, start=1):    
    try:
        print(f"\033[32m\n=== Processing {os.path.basename(pm_path)} ===\033[0m")
        print(f"\033[32m\n=== {i} of {len(inf_subset)} ===\033[0m")
        vert_fname = pm_path
        # Convert plys to vtks
        if '.ply' in vert_fname:
            ply_fname = vert_fname
            mesh, vert_fname = convert_ply_to_vtk(ply_fname, save=True)

        # Latent encoding
        if fast_mode:
            # Build the SDF dataset using all surface samples
            points, sdf_vals, sdf_dataset, sample_dict = build_sdf_dataset(vert_fname, config, n_samples=None) # Use all points instead of downsampling by n_samples
           
            # Fast mode: one-shot encoder instead of full latent optimization 
            print("\n-----Fast mode: encoding latent (single forward pass)----\n")
            latent_opt = encode_latent_pointnet(encoder_ckpt, points, sdf_vals, device)
            if best_cfg['iters'] > 0:
                print(f"Refining encoder latent for {best_cfg['iters']} iters (lr={best_cfg['lr']}, lambda={best_cfg['lambda_reg']})...")
                latent_opt, _ = optimize_latent_partial(model, points.squeeze(), sdf_vals, config['latent_size'], latent_init=latent_opt, top_k=best_cfg['top_k'],
                                                        iters=best_cfg['iters'], lr=best_cfg['lr'], lambda_reg=best_cfg['lambda_reg'], clamp_val=None,
                                                        latent_std=best_cfg['latent_std'], scheduler_step=800, 
                                                        scheduler_gamma=0.7, batch_inference_size=32768, multi_stage=True, device=device)        

        else:
            # Setup your dataset with just one mesh
            points, sdf_vals, sdf_dataset, sample_dict = build_sdf_dataset(vert_fname, config, n_samples=240)

            # Encode latent via 2 stage optimization (auto-decoder framework)
            latent_opt = encode_latent(decoder=model, points=points.squeeze(), sdf_vals=sdf_vals, latent_dim=latent_codes.shape[1], 
                                    mean_latent=mean_latent, latent_codes=latent_codes, top_k_reg=best_cfg['top_k'], latent_std=best_cfg['latent_std'],
                                    iters1=best_cfg['iters1'], iters2=best_cfg['iters2'], lr1=best_cfg['lr1'], lr2=best_cfg['lr2'], 
                                    lambda_reg1=best_cfg['lambda1'], lambda_reg2=best_cfg['lambda2'], clamp_val1=best_cfg['clamp1'], clamp_val2=best_cfg['clamp2'], 
                                    scheduler_step1=best_cfg['sched_step'], scheduler_step2=best_cfg['sched_step'], scheduler_gamma1=best_cfg['sched_gamma1'],
                                    scheduler_gamma2=best_cfg['sched_gamma2'], batch_inference_size=best_cfg['batch_infer']) 

        # Reconstruction mesh from latent
        mesh_out = reconstruct_mesh_from_latent(vert_fname, model, latent_opt, config)

        # Normalize and scale output using model config training params
        center, max_radius = get_norm_params(sdf_dataset, sample_dict, vert_fname)
        mesh_pv = normalize_mesh(mesh_out, vert_fname, config, center, max_radius)
        
        # Calculate chamfer distance between shape completed and original-ground truth mesh
        pred = mesh_pv.clean().triangulate().extract_surface(algorithm=None)
        gt = pv.read(gt_path).triangulate().extract_surface(algorithm=None)
        cd = chamfer_distance(pred, gt, n_samples=20000)
        print(f"\n{os.path.basename(pm_path)} Chamfer={cd:.4f}\n") 
        regions = {}
        if FOSSIL_DIR:
            label_path = os.path.join(LABEL_DIR, os.path.basename(pm_path).replace("_hollow_cut", "").replace("_align", ""))
            regions = region_errors(pred, gt, label_path)                            # intact / filled
            pred_shape = undo_pose_error(pred, pm_path, label_path)                  # alignment error removed
            regions["chamfer_shape"] = chamfer_distance(pred_shape, gt, n_samples=20000)
            regions.update({k + "_shape": v for k, v in region_errors(pred_shape, gt, label_path).items()})
            print({k: round(float(v), 4) for k, v in regions.items()})
        # Log results to csv
        row = pd.DataFrame([{'mesh': os.path.basename(pm_path), 'chamfer': cd, 'gt_path': gt_path, **regions}])
        row.reindex(columns=COLS).to_csv(csv_file, index=False, header=False)
        csv_file.flush()

    except Exception as e:
        print(f"\033[31mERROR processing {os.path.basename(pm_path)}: {e}\033[0m")
        # Log results to csv
        row = pd.DataFrame([{'mesh': os.path.basename(pm_path), 'chamfer': None, 'gt_path': gt_path}])
        row.reindex(columns=COLS).to_csv(csv_file, index=False, header=False)
        csv_file.flush()
        continue

# Save results
csv_file.close()
summary_df = pd.read_csv(summary_df_fpath)
print(f"\nMedians across {summary_df['chamfer'].notna().sum()} of {len(summary_df)} meshes:")
print(summary_df.drop(columns=["mesh", "gt_path"]).median().round(4).to_string())
print("Outputs logged to: ", summary_df_fpath)

sys.stdout.flush()
sys.stderr.flush()
os._exit(0)