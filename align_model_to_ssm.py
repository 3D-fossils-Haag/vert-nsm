# Align new fossils / meshes to the atlas frame with any of three methods:
#   "lm"      : Procrustes on landmarks
#   "mw_surf" : MorphoWeave SSM pose search, surface only
#   "mw_lms"  : MorphoWeave SSM pose search, surface + landmarks
# Each mode writes its own <in_dir>_aligned_<mode>/ (models/ and lms/) and, in eval mode, its own pose_log_<mode>.csv.
import numpy as np
import pyvista as pv
import os
import sys
import time
import pandas as pd
from NSM.alignment import load_mrk_json, save_mrk_json, align_to_template, rms_err_pct
from NSM.helper_funcs import convert_ply_to_vtk

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
TRAIN_DIR = "run_v72"                          # TO DO: training directory containing model ckpt and latent codes
ALIGN_MODES = ["lm", "mw_surf", "mw_lms"]      # TO DO: any subset of "lm", "mw_surf", "mw_lms"
COVERAGE = 1.0                                 # TO DO: fraction of bone present (MorphoWeave only; 1.0 for complete meshes)
EVAL_FOSSILS = False                           # TO DO: True = fossil evaluation mode (synthetic fossils from perturb_align_scale_fossils.py)
MW_PYTHON = "/home/kaubricot/Downloads/SlicerMorphoWeave-perf-robust-pose-search/MorphoWeaveShapeCompletion/Resources/Python"   # TO DO
RAS_TO_LPS = np.array([-1.0, -1.0, 1.0])       # set to np.ones(3) if ssm_model.npz is already LPS

for m in ALIGN_MODES:
    if m not in ("lm", "mw_surf", "mw_lms"):
        raise ValueError(f"Unknown align mode: {m}")

# Atlas
mu_L_path = "atlas_db/sparse_landmarks.mrk.json"
mu_L, atlas_labels = load_mrk_json(mu_L_path)
mu_L = mu_L.astype(float)
mu_M_path = "atlas_db/template_model.ply"
mu_M = pv.read(mu_M_path)

# MorphoWeave setup (only if needed)
if any(m.startswith("mw") for m in ALIGN_MODES):
    sys.path.insert(0, MW_PYTHON)
    import rustcpd
    from MorphoWeaveShapeCompletionCore import CompletionSettings, match_landmarks, run_completion
    z = np.load("atlas_db/ssm_model.npz")
    ssm_mean = z["mean_shape"].astype(float) * RAS_TO_LPS          # npz is RAS (Slicer); meshes and markups are LPS
    ssm_modes = z["modes"].astype(float) * RAS_TO_LPS[:, None]
    ssm_eig = z["eigenvalues"].astype(float)
    template = np.asarray(mu_M.points, float)
    dense = load_mrk_json("atlas_db/dense_correspondences.mrk.json")[0].astype(float)

# Save copy of reference SSM mesh and lms in train_dir
os.makedirs(os.path.join(TRAIN_DIR, "fossils/atlas"), exist_ok=True)
mu_M.save(os.path.join(TRAIN_DIR, "fossils/atlas", os.path.basename(mu_M_path)))
save_mrk_json(mu_L, os.path.join(TRAIN_DIR, "fossils/atlas", os.path.basename(mu_L_path)), template_path=mu_L_path)

# ----------------------------------------------------------------------------
# Input dirs (with models/ and lms/ subfolders)
# ----------------------------------------------------------------------------
if EVAL_FOSSILS:
    perturb_dir = "perturbed_preprocessed"                    # TO DO: "perturbed" or "perturbed_preprocessed"
    in_dir = os.path.join(perturb_dir, "orig")
    orig_dir = "fossilized_preprocessed" if "preprocessed" in perturb_dir else "fossilized"   # unperturbed fossils
else:
    in_dir = "/home/kaubricot/Downloads/NSM/nsm/ood_data/snake/Acrochrodidae_Acrocordis_granulatus_UF87078"   # TO DO: any dir with models/ and lms/

models_dir = os.path.join(in_dir, "models")
lms_dir = os.path.join(in_dir, "lms")
lm_files = {f.lower(): f for f in os.listdir(lms_dir)} if os.path.isdir(lms_dir) else {}   # case-insensitive lookup

# Convert any PLYs to VTK
[convert_ply_to_vtk(os.path.join(models_dir, f), save=True) for f in sorted(os.listdir(models_dir)) if f.endswith(".ply")]
meshes = sorted(f for f in os.listdir(models_dir) if f.endswith(".vtk"))
print(f"Found {len(meshes)} meshes; modes: {', '.join(ALIGN_MODES)}")

# ----------------------------------------------------------------------------
# Align
# ----------------------------------------------------------------------------
for mode in ALIGN_MODES:
    print(f"\n===== Mode: {mode} =====")
    out_dir = os.path.join(perturb_dir, f"aligned_{mode}") if EVAL_FOSSILS else in_dir + f"_aligned_{mode}"
    out_models_dir = os.path.join(out_dir, "models")
    out_lms_dir = os.path.join(out_dir, "lms")
    os.makedirs(out_models_dir, exist_ok=True)
    os.makedirs(out_lms_dir, exist_ok=True)
    log_path = os.path.join(perturb_dir, f"pose_log_{mode}.csv") if EVAL_FOSSILS else None
    rows = []

    for mesh in meshes:
        # Build filepaths
        base = os.path.splitext(mesh)[0]
        lm_file = base.split("_hollow")[0] + ".mrk.json"          # also handles prep_nsm's _hollow_cut
        mesh_path = os.path.join(models_dir, mesh)
        lm_path = os.path.join(lms_dir, lm_files[lm_file.lower()]) if lm_file.lower() in lm_files else None
        print(f"\nInspecting mesh: {mesh}")
        print(f"and landmark: {lm_file if lm_path else '(none)'}")

        row = dict(fossil=mesh, mode=mode)
        t0 = time.time()
        if not lm_path and mode != "mw_surf":
            print(f"\033[91mMissing landmarks for {base}, skipping.\033[0m")
            if EVAL_FOSSILS:
                row.update(status="error", error="missing landmarks")
                rows.append(row)
                pd.DataFrame(rows).to_csv(log_path, index=False)
            continue

        # Load mesh and landmarks
        Y_M = pv.read(mesh_path)
        Y_L, idx = None, None
        if lm_path:
            Y_L, _, idx = load_mrk_json(lm_path, return_idx=True)
            Y_L = Y_L.astype(float)

        # Estimate transform into the atlas frame
        try:
            if mode == "lm":
                s_est, R_est, t_est = align_to_template(mu_L[idx], Y_L)
                to_frame = lambda P: s_est * np.asarray(P, float) @ R_est + t_est
            else:
                use_lm = mode == "mw_lms"
                landmarks = (match_landmarks(atlas_labels, mu_L, [atlas_labels[i] for i in idx], Y_L, dense)
                             if use_lm else None)
                settings = CompletionSettings(coverage=COVERAGE, use_landmarks=use_lm, pipeline="robust", seed=0)
                res = run_completion(np.asarray(Y_M.points, float), ssm_mean, ssm_modes, ssm_eig, settings,
                                     rustcpd_module=rustcpd, landmarks=landmarks, template_points=template)
                s_est, R_est, t_est = res.world_scale, res.world_rotation, res.world_translation
                # MorphoWeave returns atlas->specimen (x_f = s * x @ R + t); invert it
                to_frame = lambda P: (np.asarray(P, float) - t_est) @ R_est.T / s_est
                row["sigma2"] = res.normalized_sigma2
        except Exception as e:  # noqa: BLE001
            print(f"\033[91mAlignment failed for {base}: {type(e).__name__}: {e}\033[0m")
            if EVAL_FOSSILS:
                row.update(status="error", error=f"{type(e).__name__}: {e}")
                rows.append(row)
                pd.DataFrame(rows).to_csv(log_path, index=False)
            continue

        # Apply transform to mesh and fix normals
        Y_M_aligned = Y_M.copy()
        Y_M_aligned.points = to_frame(Y_M.points)
        if "Normals" in Y_M_aligned.point_data:
            Y_M_aligned.point_data.remove("Normals")
        Y_M_aligned.compute_normals(cell_normals=False, point_normals=True, inplace=True)
        Y_M_aligned.save(os.path.join(out_models_dir, base + "_align.vtk"))

        # Save aligned landmarks and report fit
        if lm_path:
            Y_L_aligned = to_frame(Y_L)
            save_mrk_json(Y_L_aligned, os.path.join(out_lms_dir, base + "_align.mrk.json"), template_path=lm_path, idx=idx)
            row["mean_lm_error"] = float(np.mean(np.linalg.norm(mu_L[idx] - Y_L_aligned, axis=1)))
            print(f"  Mean LM error: {row['mean_lm_error']:.6f}")
        print(f"  Scale: {s_est:.6f}  Determinant: {np.linalg.det(R_est):.6f}")

        # Fossil evaluation mode: alignment error vs the unperturbed fossil (RMS vertex displacement, % of bone size)
        if not EVAL_FOSSILS:
            continue
        row.update(status="ok", world_scale=s_est, n_landmarks=len(idx) if lm_path else 0)
        orig_path = os.path.join(orig_dir, mesh)
        if os.path.exists(orig_path):
            orig = np.asarray(pv.read(orig_path).points, float)
            aligned = np.asarray(Y_M_aligned.points, float)
            if len(orig) == len(aligned):
                row["rms_err_pct"] = rms_err_pct(aligned, orig)
                print(f"  Alignment error: {row['rms_err_pct']:.2f}% of size")
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        pd.DataFrame(rows).to_csv(log_path, index=False)   # saved after each fossil