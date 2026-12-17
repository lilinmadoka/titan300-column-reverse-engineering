"""Track C: Zero-leakage physics-informed ML modules for Titan 300 L2/L3.

ALL training data is generated strictly offline from the PUBLIC PRIOR
(NominalModel + score.prior_sigma). No ColumnOracle(seed) is ever instantiated
or read during training or hyperparameter selection.

Three modular, independently ablatable ML components:
  1. AmortizedWarmStarter (RidgeCV on 320 prior-sampled synthetic columns):
     maps normalized camera/Au/radius/current observations to an initial
     parameter vector x_init, guarded by exact physics objective improvement.
  2. DiscrepancySurrogate (OOF-gated per-frame RidgeCV on full-camera prior columns):
     predicts state-dependent camera-minus-ray bias delta(u; x_hat) and residual
     systematic floor sigma_sys(u), activating shifts ONLY where leave-one-column-out
     CV proves genuine variance reduction (never overfitting random DIRECT_8192 noise).
  3. ScoreOptimalCalibrator (LOCO-CV shrinkage log-scale optimizer on full-camera
     prior columns): learns per-parameter-group uncertainty multipliers directly
     maximizing the exact official Winkler interval score S_itv.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracle_compat as oc  # noqa: E402
import physics as ph  # noqa: E402


def _resolve_model_dir() -> Path:
    """Prefer sibling `./models` (standalone bundle); fall back to repo `outputs/titan_next/models`."""
    local_dir = HERE / "models"
    if local_dir.is_dir():
        return local_dir
    if len(HERE.parents) >= 2:
        return HERE.parents[1] / "outputs" / "titan_next" / "models"
    return local_dir


MODEL_DIR = _resolve_model_dir()


def _sample_prior_x(keys: list[tuple[str, str]], rng: np.random.Generator) -> np.ndarray:
    """Sample one synthetic column parameter vector x in prior units strictly from the public prior."""
    x = np.zeros(len(keys), dtype=float)
    for i, (_, k) in enumerate(keys):
        if k == "hysteresis":
            # Uniform [0.0005, 0.005] around center 0.00275, prior_sigma = 0.002 -> [-1.125, +1.125]
            x[i] = float(rng.uniform(-1.05, 1.05))
        else:
            x[i] = float(np.clip(rng.normal(0.0, 1.0), -2.2, 2.2))
    return x


def _param_group(name: str, key: str) -> str:
    if key == "z_mm":
        if name in (ph.C1, ph.C2, "c2_aperture", ph.C3, ph.GUN):
            return "z_upstream"
        return "z_downstream"
    if key == "hysteresis":
        return "hysteresis"
    if key == "half_width_mm":
        return "half_width_mm"
    if "rotation" in key:
        return "rotation"
    return "gain_strength"


def _official_interval_score(err_over_sp: np.ndarray, sig_over_sp: np.ndarray) -> float:
    """Exact official score.py interval score: 1 / (1 + IS / (4 * sp)), IS = 4*s + 40*max(0, |e| - 2*s)."""
    s = np.maximum(sig_over_sp, 1e-6)
    e = np.abs(err_over_sp)
    is_norm = s + 10.0 * np.maximum(0.0, e - 2.0 * s)  # IS / (4 * sp)
    return float(np.mean(1.0 / (1.0 + is_norm)))


# =============================================================================
# 1. Feature Extraction for Amortized Warm-Starter (ML-1)
# =============================================================================

def _compute_nominal_reference(level: str) -> dict:
    """Compute public nominal predictions at x=0 for feature normalization."""
    m = ph.TitanModelV2(level)
    sched = ph.design_v2(level)
    x0 = np.zeros(m.size, dtype=float)
    xy_idx = [i for i, r in enumerate(sched) if r["kind"] == "centroid"]
    au_idx = [i for i, r in enumerate(sched) if r["kind"] == "au"]
    cur_idx = [i for i, r in enumerate(sched) if r["kind"] == "current"]
    rad_idx = [i for i, r in enumerate(sched) if r.get("use_radius")]

    xy_nom = m.predict_xy(x0, [sched[i] for i in xy_idx])
    au_nom = m.predict_au(x0, [sched[i] for i in au_idx])
    rad_nom = m.predict_radius(x0, [sched[i] for i in rad_idx])
    cur_nom = m.log_current_v2(x0, [sched[i] for i in cur_idx]) if cur_idx else np.zeros(0)
    return {
        "keys": [[n, k] for n, k in m.keys],
        "xy_idx": xy_idx,
        "au_idx": au_idx,
        "cur_idx": cur_idx,
        "rad_idx": rad_idx,
        "xy_nom": xy_nom.tolist(),
        "au_nom": au_nom.tolist(),
        "rad_nom": np.where(np.isfinite(rad_nom), rad_nom, 100.0).tolist(),
        "cur_nom": np.where(np.isfinite(cur_nom), cur_nom, 0.0).tolist(),
    }


def _extract_warmstart_features(rows: list[dict], nom_ref: dict) -> np.ndarray:
    """Convert raw blind measurements.json rows into a fixed-length normalized feature vector."""
    feats: list[float] = []
    xy_nom = np.asarray(nom_ref["xy_nom"], dtype=float)
    for k, idx in enumerate(nom_ref["xy_idx"]):
        r = rows[idx]
        if "xy_um" in r:
            d = (np.asarray(r["xy_um"], dtype=float) - xy_nom[k]) / max(200.0, float(np.linalg.norm(xy_nom[k])))
            feats.extend([float(np.clip(d[0], -5.0, 5.0)), float(np.clip(d[1], -5.0, 5.0))])
        else:
            feats.extend([0.0, 0.0])

    # Rotation-invariant Au {200} features: |d1| / |nom| - 1 (immune to 90-deg ambiguity!)
    au_nom = np.asarray(nom_ref["au_nom"], dtype=float)
    for k, idx in enumerate(nom_ref["au_idx"]):
        r = rows[idx]
        p_norm = max(500.0, float(np.linalg.norm(au_nom[k, :2])))
        if "au_pair1_um" in r:
            n1 = float(np.linalg.norm(r["au_pair1_um"]))
            n2 = float(np.linalg.norm(r["au_pair2_um"]))
            rel = (0.5 * (n1 + n2) - p_norm) / p_norm
            # Also 4-fold invariant cos(4*theta), sin(4*theta) relative to nominal angle!
            ang_obs = math.atan2(r["au_pair1_um"][1], r["au_pair1_um"][0])
            ang_nom = math.atan2(au_nom[k, 1], au_nom[k, 0])
            da = 4.0 * (ang_obs - ang_nom)
            feats.extend([float(np.clip(rel, -3.0, 3.0)), math.cos(da) - 1.0, math.sin(da)])
        else:
            feats.extend([0.0, 0.0, 0.0])

    rad_nom = np.asarray(nom_ref["rad_nom"], dtype=float)
    for k, idx in enumerate(nom_ref["rad_idx"]):
        r = rows[idx]
        if "radius_um" in r and 40.0 <= float(r["radius_um"]) <= 1500.0:
            rel = math.log(float(r["radius_um"]) / max(rad_nom[k], 20.0))
            feats.append(float(np.clip(rel, -3.0, 3.0)))
        else:
            feats.append(0.0)

    if nom_ref["cur_idx"]:
        i0_cands = [
            r["current"]
            for r in rows
            if not r.get("specimen", False)
            and not any(v != 0.0 for v in r["settings"].values())
            and r.get("current", 0.0) > 0.0
        ]
        i0 = float(i0_cands[0]) if i0_cands else 1.0
        cur_nom = np.asarray(nom_ref["cur_nom"], dtype=float)
        for k, idx in enumerate(nom_ref["cur_idx"]):
            c = float(rows[idx].get("current", 0.0))
            if c > 0.0:
                val = math.log(c / i0) - cur_nom[k]
                feats.append(float(np.clip(val, -4.0, 4.0)))
            else:
                feats.append(0.0)
    return np.asarray(feats, dtype=float)


def _synth_ray_batch_worker(args: tuple[str, int, int, dict]) -> tuple[np.ndarray, np.ndarray]:
    """Generate fast prior-sampled synthetic ray observations strictly from NominalModel."""
    level, n_samples, seed_offset, nom_ref = args
    ph.ensure_setup()
    m = ph.TitanModelV2(level)
    sched = ph.design_v2(level)
    rng = np.random.default_rng(20261215 + seed_offset)

    xy_rows = [sched[i] for i in nom_ref["xy_idx"]]
    au_rows = [sched[i] for i in nom_ref["au_idx"]]
    rad_rows = [sched[i] for i in nom_ref["rad_idx"]]
    cur_rows = [sched[i] for i in nom_ref["cur_idx"]]

    X_feats, Y_true = [], []
    for _ in range(n_samples):
        x = _sample_prior_x(m.keys, rng)
        try:
            p_xy = m.predict_xy(x, xy_rows)
            p_au = m.predict_au(x, au_rows)
            p_rad = m.predict_radius(x, rad_rows)
            p_cur = m.log_current_v2(x, cur_rows) if cur_rows else np.zeros(0)
        except Exception:
            continue
        if not (np.isfinite(p_xy).all() and np.isfinite(p_au).all()):
            continue

        # Construct synthetic measurement rows with realistic noise
        syn_rows = [dict(r) | {"current": 1.0} for r in sched]
        for k, idx in enumerate(nom_ref["xy_idx"]):
            sig = max(1.5, 0.002 * float(np.linalg.norm(p_xy[k])))
            syn_rows[idx]["xy_um"] = (p_xy[k] + rng.normal(0.0, sig, 2)).tolist()
        for k, idx in enumerate(nom_ref["au_idx"]):
            sig = max(1.5, 0.0005 * float(np.linalg.norm(p_au[k, :2])))
            syn_rows[idx]["au_pair1_um"] = (p_au[k, :2] + rng.normal(0.0, sig, 2)).tolist()
            syn_rows[idx]["au_pair2_um"] = (p_au[k, 2:] + rng.normal(0.0, sig, 2)).tolist()
        for k, idx in enumerate(nom_ref["rad_idx"]):
            if np.isfinite(p_rad[k]) and 40.0 <= p_rad[k] <= 1500.0:
                syn_rows[idx]["radius_um"] = float(p_rad[k] * (1.0 + rng.normal(0.0, 0.005)))
        for k, idx in enumerate(nom_ref["cur_idx"]):
            if np.isfinite(p_cur[k]):
                syn_rows[idx]["current"] = float(math.exp(p_cur[k] + rng.normal(0.0, 0.003)))
        X_feats.append(_extract_warmstart_features(syn_rows, nom_ref))
        Y_true.append(x)
    return np.asarray(X_feats, dtype=float), np.asarray(Y_true, dtype=float)


# =============================================================================
# 2. Full-Camera Prior Synthetic Generator for ML-2 & ML-3 (Zero Leakage!)
# =============================================================================

def _full_camera_prior_worker(args: tuple[str, int, int, bool]) -> dict:
    """Instantiate NominalModel(level) at a prior-sampled theta_k, run full camera
    acquire() for the entire v2 schedule, record exact camera-minus-ray discrepancies,
    and run physics_v2 fit to collect exact (error, std_raw) pairs for uncertainty calibration.

    STRICTLY ZERO ColumnOracle(seed) CALLS!
    """
    level, syn_id, binning, is_nominal = args
    ph.ensure_setup()
    NominalModel, _ = oc.import_nominal_model()

    m = ph.TitanModelV2(level)
    rng = np.random.default_rng(900000 + (0 if level == "L2" else 10000) + syn_id)
    x_true = np.zeros(m.size, dtype=float) if is_nominal else _sample_prior_x(m.keys, rng)

    nm = NominalModel(level)
    params = dict(zip(m.keys, m.center + x_true * m.prior))
    nm.set_params(params)

    # Full camera acquisition via public NominalModel (same physics as ColumnOracle!)
    sched = ph.design_v2(level)
    rows = []
    for j, row in enumerate(sched):
        ph.set_controls_v2(nm, level, row)
        kind = row["kind"]
        reps = 1 if kind == "current" else max(1, int(row.get("reps", 1)))
        try:
            exp_s, use_bin = ph.choose_exposure_and_binning(row, binning=binning)
            img_sum = None
            pixel_size_m = 0.0
            current_val = 0.0
            is_dir_any = False
            n_eff_total = 0.0
            for rep in range(reps):
                shot = nm.acquire(exposure_s=exp_s, binning=use_bin, seed=100000 * syn_id + 100 * j + rep)
                current_val = float(shot["beam_current_A"])
                if kind == "current":
                    break
                arr = np.asarray(shot["image"], dtype=float)
                pixel_size_m = float(shot["pixel_size_m"])
                is_d, n_eff_k = ph.detect_direct_fallback(arr, radius_um=500.0 if kind == "au" else None)
                is_dir_any = is_dir_any or bool(is_d)
                n_eff_total += float(n_eff_k)
                img_sum = arr.copy() if img_sum is None else img_sum + arr
            rec_row = dict(row) | {"current": current_val, "reps": reps, "reps_acquired": reps}
            if kind == "au":
                try:
                    rec_row |= ph.extract_au_spots_blind(
                        {"image": img_sum, "pixel_size_m": pixel_size_m},
                        is_direct_override=is_dir_any,
                        n_eff_override=n_eff_total,
                    )
                except ValueError as exc:
                    rec_row |= {"rejected": str(exc)}
            elif kind == "centroid":
                try:
                    rec_row |= ph.extract_centroid_v2(
                        {"image": img_sum, "pixel_size_m": pixel_size_m},
                        is_direct_override=is_dir_any,
                        n_eff_override=n_eff_total,
                    )
                except ValueError as exc:
                    rec_row |= {"rejected": str(exc)}
        except Exception as exc:
            rec_row = dict(row) | {"current": 0.0, "rejected": f"acquire_error: {exc}"}
        rows.append(rec_row)

    # Compute post-exact-map residual discrepancy at true x_true for every centroid frame
    xy_idx = [i for i, r in enumerate(sched) if r["kind"] == "centroid"]
    xy_sched = [sched[i] for i in xy_idx]
    xy_pred_ray = m.predict_xy(x_true, xy_sched)
    xy_pred_map, _, _, _, _ = m.predict_exact_maps(x_true, xy_sched, [], [])
    xy_pred_true = np.where(np.isfinite(xy_pred_map), xy_pred_map, xy_pred_ray)
    discrepancies = {}
    for k, idx in enumerate(xy_idx):
        r = rows[idx]
        if "xy_um" in r:
            obs = np.asarray(r["xy_um"], dtype=float)
            delta = obs - xy_pred_true[k]
            discrepancies[str(idx)] = {
                "delta": delta.tolist(),
                "xy_pred": xy_pred_true[k].tolist(),
                "radius_um": float(r["radius_um"]),
                "sigma_um": r["sigma_um"],
                "is_direct": bool(r.get("is_direct", False)),
            }

    # Run pure-physics fit_v2 on this synthetic column to collect exact calibration pairs!
    sub, diag = m.fit_v2(rows, use_au=True, use_radius=True)
    x_hat = np.asarray(diag["x_hat"], dtype=float)
    std_raw = np.array([diag["sigma_over_prior"][f"{n}.{k}"] for n, k in m.keys], dtype=float)
    err_over_sp = np.abs(x_hat - x_true)

    return {
        "syn_id": syn_id,
        "is_nominal": is_nominal,
        "level": level,
        "x_true": x_true.tolist(),
        "x_hat": x_hat.tolist(),
        "std_raw": std_raw.tolist(),
        "err_over_sp": err_over_sp.tolist(),
        "converged": bool(diag["converged"]),
        "xy_rms": float(diag["xy_rms"]),
        "au_rms": float(diag["au_rms"]) if diag["au_rms"] is not None else 1.0,
        "au_matched": int(diag["au_matched"]),
        "discrepancies": discrepancies,
        "rows": rows,
    }


# =============================================================================
# 3. Training & Serialization of the Complete Track C ML Bundle
# =============================================================================

def _frame_bias_features(xy_pred: np.ndarray, radius_um: float, x_vec: np.ndarray, active_idx: list[int]) -> np.ndarray:
    """Compact physical feature vector for per-frame state-dependent discrepancy prediction."""
    r_xy = float(np.linalg.norm(xy_pred))
    base = [xy_pred[0] / 1000.0, xy_pred[1] / 1000.0, r_xy / 1000.0, radius_um / 1000.0]
    for idx in active_idx:
        base.append(float(x_vec[idx]))
    return np.asarray(base, dtype=float)


def train_ml_bundle(
    level: str,
    *,
    n_warm_synth: int = 240,
    n_cam_synth: int = 16,
    workers: int = 3,
    binning: int = 2,
    model_prefix: str = "ml_",
) -> dict:
    """Train ML-1 (warm-start), ML-2 (state-dependent discrepancy), and ML-3 (score-optimal
    uncertainty calibrator) strictly on offline prior-sampled synthetic columns."""
    from sklearn.linear_model import RidgeCV

    ph.ensure_setup()
    t0 = time.monotonic()
    print(f"[ML {level}] Step 1/3: Computing public nominal reference & {n_warm_synth} ray-synthetic columns...", flush=True)
    nom_ref = _compute_nominal_reference(level)
    keys = [tuple(k) for k in nom_ref["keys"]]
    sched = ph.design_v2(level)

    # --- ML-1: Amortized Warm-Starter ---
    per_w = max(1, n_warm_synth // workers)
    ray_tasks = [(level, per_w, w * 1000 + (0 if level == "L2" else 50000), nom_ref) for w in range(workers)]
    Xs, Ys = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for xf, yt in pool.map(_synth_ray_batch_worker, ray_tasks):
            if len(xf):
                Xs.append(xf)
                Ys.append(yt)
    X_warm = np.vstack(Xs)
    Y_warm = np.vstack(Ys)

    # 80/20 held-out synthetic split to log honest offline R^2 & RMSE
    n_tr = int(0.8 * len(X_warm))
    mu_x = X_warm[:n_tr].mean(axis=0)
    sd_x = np.where(X_warm[:n_tr].std(axis=0) > 1e-6, X_warm[:n_tr].std(axis=0), 1.0)
    Xn_tr = (X_warm[:n_tr] - mu_x) / sd_x
    Xn_va = (X_warm[n_tr:] - mu_x) / sd_x
    warm_model_val = RidgeCV(alphas=np.logspace(-1, 4, 24)).fit(Xn_tr, Y_warm[:n_tr])
    pred_va = warm_model_val.predict(Xn_va)
    warm_val_rmse = float(np.sqrt(np.mean((pred_va - Y_warm[n_tr:]) ** 2)))
    warm_val_r2 = float(
        1.0 - np.sum((pred_va - Y_warm[n_tr:]) ** 2) / max(np.sum((Y_warm[n_tr:] - Y_warm[n_tr:].mean(0)) ** 2), 1e-9)
    )
    # Refit on all synthetic ray samples for final deployment
    mu_all = X_warm.mean(axis=0)
    sd_all = np.where(X_warm.std(axis=0) > 1e-6, X_warm.std(axis=0), 1.0)
    warm_final = RidgeCV(alphas=np.logspace(-1, 4, 24)).fit((X_warm - mu_all) / sd_all, Y_warm)
    print(
        f"[ML {level}] ML-1 WarmStarter trained on {len(X_warm)} synthetic columns: "
        f"val RMSE={warm_val_rmse:.3f} sigma_prior, R^2={warm_val_r2:.3f}, alpha={float(warm_final.alpha_):.1f}",
        flush=True,
    )

    # --- Full-camera prior synthetic cohort (1 nominal + n_cam_synth random prior columns) ---
    print(f"[ML {level}] Step 2/3: Running {n_cam_synth + 1} full-camera prior-sampled columns on NominalModel...", flush=True)
    cam_tasks = [(level, 0, binning, True)] + [(level, k, binning, False) for k in range(1, n_cam_synth + 1)]
    cam_records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_full_camera_prior_worker, t): t[1] for t in cam_tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            cam_records.append(rec)
            print(
                f"  [ML {level} cam {len(cam_records):2d}/{len(cam_tasks)}] syn_id={rec['syn_id']:2d} "
                f"conv={rec['converged']} au={rec['au_matched']} xy_rms={rec['xy_rms']:.2f} "
                f"mean_|e|/sp={np.mean(rec['err_over_sp']):.4f}",
                flush=True,
            )
    cam_records.sort(key=lambda r: r["syn_id"])

    # --- ML-2: OOF-Gated State-Dependent Discrepancy Surrogate ---
    print(f"[ML {level}] Step 3/4: Fitting OOF-gated ML-2 DiscrepancySurrogate...", flush=True)
    m_tmp = ph.TitanModelV2(level)
    active_by_idx = {
        idx: [i for i, (n, _) in enumerate(keys) if bool(m_tmp.depends([sched[idx]], n)[0])]
        for idx in nom_ref["xy_idx"]
    }

    def fit_bias_frames_on_subset(sub_records: list[dict]) -> dict:
        b_frames = {}
        for idx in nom_ref["xy_idx"]:
            active_idx = active_by_idx[idx]
            samples = []
            for rec in sub_records:
                d = rec["discrepancies"].get(str(idx))
                if d is not None:
                    samples.append((rec["syn_id"], np.asarray(rec["x_true"], dtype=float), d))
            if len(samples) < 5:
                continue

            dir_frac = float(np.mean([s[2]["is_direct"] for s in samples]))
            Y_d = np.array([s[2]["delta"] for s in samples], dtype=float)
            raw_mse = float(np.mean(Y_d**2))
            if dir_frac > 0.25 or raw_mse < 0.25:
                continue

            F = np.array(
                [_frame_bias_features(np.asarray(s[2]["xy_pred"]), s[2]["radius_um"], s[1], active_idx) for s in samples],
                dtype=float,
            )
            oof_const = np.zeros_like(Y_d)
            oof_ridge = np.zeros_like(Y_d)
            for i in range(len(samples)):
                mask = np.arange(len(samples)) != i
                oof_const[i] = Y_d[mask].mean(axis=0)
                f_tr, y_tr = F[mask], Y_d[mask]
                f_mu = f_tr.mean(axis=0)
                f_sd = np.where(f_tr.std(axis=0) > 1e-6, f_tr.std(axis=0), 1.0)
                reg = RidgeCV(alphas=np.logspace(0, 4, 15)).fit((f_tr - f_mu) / f_sd, y_tr)
                oof_ridge[i] = reg.predict(((F[i] - f_mu) / f_sd)[None, :])[0]

            mse_const = float(np.mean((Y_d - oof_const) ** 2))
            mse_ridge = float(np.mean((Y_d - oof_ridge) ** 2))
            best_mse = min(mse_const, mse_ridge)
            if best_mse < 0.75 * raw_mse:
                if mse_ridge < 0.92 * mse_const:
                    f_mu = F.mean(axis=0)
                    f_sd = np.where(F.std(axis=0) > 1e-6, F.std(axis=0), 1.0)
                    reg_full = RidgeCV(alphas=np.logspace(0, 4, 15)).fit((F - f_mu) / f_sd, Y_d)
                    oof_res_std = np.sqrt(np.mean((Y_d - oof_ridge) ** 2, axis=0))
                    b_frames[str(idx)] = {
                        "mode": "ridge",
                        "active_idx": active_idx,
                        "f_mu": f_mu.tolist(),
                        "f_sd": f_sd.tolist(),
                        "coef": reg_full.coef_.tolist(),
                        "intercept": reg_full.intercept_.tolist(),
                        "oof_std": oof_res_std.tolist(),
                        "raw_rms": round(math.sqrt(raw_mse), 3),
                        "oof_rms": round(math.sqrt(mse_ridge), 3),
                    }
                else:
                    oof_res_std = np.sqrt(np.mean((Y_d - oof_const) ** 2, axis=0))
                    b_frames[str(idx)] = {
                        "mode": "const",
                        "shift": Y_d.mean(axis=0).tolist(),
                        "oof_std": oof_res_std.tolist(),
                        "raw_rms": round(math.sqrt(raw_mse), 3),
                        "oof_rms": round(math.sqrt(mse_const), 3),
                    }
        return b_frames

    bias_frames = fit_bias_frames_on_subset(cam_records)
    gated_count = len(bias_frames)

    # --- ML-3: Exact-Metric Per-Parameter-Group Uncertainty Calibrator (Pre-Bias & Post-ML-2 OOF!) ---
    cal_recs = [r for r in cam_records if (not r["is_nominal"]) and r["converged"]]
    groups = sorted({_param_group(n, k) for n, k in keys})
    group_of_p = [_param_group(n, k) for n, k in keys]
    E_mat = np.array([r["err_over_sp"] for r in cal_recs], dtype=float)
    S_mat = np.array([r["std_raw"] for r in cal_recs], dtype=float)

    def fit_group_scales(E_sub: np.ndarray, S_sub: np.ndarray, shrink_lam: float = 0.003) -> dict[str, float]:
        scales = {}
        for g in groups:
            cols = [j for j, gp in enumerate(group_of_p) if gp == g]
            eg = E_sub[:, cols].ravel()
            sg = S_sub[:, cols].ravel()

            def loss(log_a):
                a = float(np.exp(log_a[0]))
                s_cal = np.minimum(1.0, a * sg)
                itv = _official_interval_score(eg, s_cal)
                reg = shrink_lam * (log_a[0] - math.log(1.00)) ** 2
                return -itv + reg

            res = minimize(loss, x0=[math.log(1.00)], bounds=[(math.log(0.30), math.log(2.50))], method="L-BFGS-B")
            scales[g] = float(np.exp(res.x[0]))
        return scales

    def eval_loco_scales(E_m: np.ndarray, S_m: np.ndarray) -> tuple[dict[str, float], dict, dict]:
        oof_itv_16, oof_itv_cal, oof_cov_16, oof_cov_cal = [], [], [], []
        for i in range(len(E_m)):
            mask = np.arange(len(E_m)) != i
            sc_i = fit_group_scales(E_m[mask], S_m[mask])
            mult_i = np.array([sc_i[gp] for gp in group_of_p], dtype=float)
            s16 = np.minimum(1.0, 1.6 * S_m[i])
            scal = np.minimum(1.0, mult_i * S_m[i])
            oof_itv_16.append(_official_interval_score(E_m[i], s16))
            oof_itv_cal.append(_official_interval_score(E_m[i], scal))
            oof_cov_16.append(float(np.mean(E_m[i] <= 2.0 * s16)))
            oof_cov_cal.append(float(np.mean(E_m[i] <= 2.0 * scal)))
        sc_final = fit_group_scales(E_m, S_m)
        g_diag = {}
        for g in groups:
            cols = [j for j, gp in enumerate(group_of_p) if gp == g]
            z_raw = E_m[:, cols] / np.maximum(S_m[:, cols], 1e-6)
            g_diag[g] = {
                "n_params": len(cols),
                "median_abs_z_raw": round(float(np.median(z_raw)), 3),
                "p95_abs_z_raw": round(float(np.percentile(z_raw, 95)), 3),
                "learned_scale": round(sc_final[g], 4),
            }
        metrics = {
            "oof_interval_1_6x": round(float(np.mean(oof_itv_16)), 5),
            "oof_interval_ml": round(float(np.mean(oof_itv_cal)), 5),
            "oof_coverage_1_6x": round(float(np.mean(oof_cov_16)), 4),
            "oof_coverage_ml": round(float(np.mean(oof_cov_cal)), 4),
        }
        return sc_final, g_diag, metrics

    final_scales, group_diag, pre_metrics = eval_loco_scales(E_mat, S_mat)

    # Step 4/4: True Post-ML-2 OOF Residual Collection (skip redundant refit when exact maps leave 0 gated bias frames)
    if gated_count == 0:
        print(f"[ML {level}] Step 4/4: ML-2 gated 0 residual frames after exact maps; reusing pre-bias LOCO-CV scales.", flush=True)
        post_bias_scales, post_group_diag, post_metrics = dict(final_scales), group_diag, pre_metrics
    else:
        print(f"[ML {level}] Step 4/4: Running {len(cal_recs)} strict LOO post-ML-2 fits for post-bias ML-3 calibration...", flush=True)
        post_tasks = []
        for rec in cal_recs:
            sub_recs = [r for r in cam_records if r["syn_id"] != rec["syn_id"]]
            loo_bias = fit_bias_frames_on_subset(sub_recs)
            post_tasks.append((level, rec["syn_id"], rec["x_true"], rec["rows"], loo_bias, nom_ref))
        post_recs = []
        with ProcessPoolExecutor(max_workers=min(workers, len(post_tasks))) as pool:
            futs = {pool.submit(_post_bias_oof_worker, t): t[1] for t in post_tasks}
            for fut in as_completed(futs):
                pr_rec = fut.result()
                if pr_rec["converged"]:
                    post_recs.append(pr_rec)
                print(
                    f"  [ML {level} post-bias OOF {len(post_recs):2d}/{len(post_tasks)}] syn_id={pr_rec['syn_id']:2d} "
                    f"conv={pr_rec['converged']} mean_|e|/sp={np.mean(pr_rec['err_over_sp']):.4f}",
                    flush=True,
                )
        post_recs.sort(key=lambda r: r["syn_id"])
        E_post = np.array([r["err_over_sp"] for r in post_recs], dtype=float)
        S_post = np.array([r["std_raw"] for r in post_recs], dtype=float)
        post_bias_scales, post_group_diag, post_metrics = eval_loco_scales(E_post, S_post)

    bundle = {
        "version": "titan_next_ml_v4",
        "level": level,
        "zero_leakage_guarantee": "Trained strictly on NominalModel(level) with public prior samples. Zero ColumnOracle(seed) calls.",
        "train_seconds": round(time.monotonic() - t0, 1),
        "n_warm_synth": int(len(X_warm)),
        "n_cam_synth": int(len(cal_recs)),
        "nom_ref": nom_ref,
        "warm_starter": {
            "alpha": float(warm_final.alpha_),
            "val_rmse_prior_units": round(warm_val_rmse, 4),
            "val_r2": round(warm_val_r2, 4),
            "mu": mu_all.tolist(),
            "sd": sd_all.tolist(),
            "coef": warm_final.coef_.tolist(),
            "intercept": warm_final.intercept_.tolist(),
        },
        "discrepancy_surrogate": {
            "n_gated_frames": gated_count,
            "frames": bias_frames,
        },
        "uncertainty_calibrator": {
            "scales": final_scales,
            "group_diagnostics": group_diag,
            **pre_metrics,
            "post_bias_scales": post_bias_scales,
            "post_bias_group_diagnostics": post_group_diag,
            "oof_post_interval_1_6x": post_metrics["oof_interval_1_6x"],
            "oof_post_interval_ml": post_metrics["oof_interval_ml"],
            "oof_post_coverage_1_6x": post_metrics["oof_coverage_1_6x"],
            "oof_post_coverage_ml": post_metrics["oof_coverage_ml"],
        },
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / f"{model_prefix}{level}.json"
    out_path.write_text(json.dumps(bundle, indent=2) + "\n")
    print(
        f"[ML {level}] Saved {out_path} in {bundle['train_seconds']}s | "
        f"ML-2 gated={gated_count} frames | "
        f"ML-3 OOF itv: 1.6x={bundle['uncertainty_calibrator']['oof_interval_1_6x']:.5f} -> "
        f"ML={bundle['uncertainty_calibrator']['oof_interval_ml']:.5f} "
        f"(cov {bundle['uncertainty_calibrator']['oof_coverage_1_6x']:.3f} -> "
        f"{bundle['uncertainty_calibrator']['oof_coverage_ml']:.3f})",
        flush=True,
    )
    print(f"[ML {level}] Learned group scales: {json.dumps(group_diag, indent=2)}", flush=True)
    return bundle


# =============================================================================
# 4. Runtime Hooks Plugged Directly into TitanModelV2.fit_v2()
# =============================================================================

class TitanMLRuntime:
    """Inference-only wrapper around a saved ml_{level}.json bundle."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.level = bundle["level"]
        self.nom_ref = bundle["nom_ref"]
        self.xy_idx = list(self.nom_ref["xy_idx"])
        # Map (coil, drive, sorted settings items, up) -> schedule index for robust matching
        sched = ph.design_v2(self.level)
        self._row_sig_to_idx = {self._row_sig(sched[i]): i for i in self.xy_idx}

        ws = bundle["warm_starter"]
        self._ws_mu = np.asarray(ws["mu"], dtype=float)
        self._ws_sd = np.asarray(ws["sd"], dtype=float)
        self._ws_coef = np.asarray(ws["coef"], dtype=float)
        self._ws_int = np.asarray(ws["intercept"], dtype=float)

        self._bias_frames = bundle["discrepancy_surrogate"]["frames"]
        uc = bundle["uncertainty_calibrator"]
        self._scales = uc["scales"]
        self._post_bias_scales = uc.get("post_bias_scales", uc["scales"])

        # Strict offline OOF gate: activate learned uncertainty scales ONLY when the bundle's own
        # offline prior-column LOCO-CV interval score strictly improves over the fixed 1.6x baseline.
        if "oof_interval_ml" in uc and "oof_interval_1_6x" in uc:
            self._use_pre_scales = float(uc["oof_interval_ml"]) > float(uc["oof_interval_1_6x"])
        else:
            self._use_pre_scales = bool(self._scales)

        if "post_bias_scales" in uc:
            if "oof_post_interval_ml" in uc and "oof_post_interval_1_6x" in uc:
                self._use_post_scales = float(uc["oof_post_interval_ml"]) > float(uc["oof_post_interval_1_6x"])
            else:
                self._use_post_scales = bool(self._post_bias_scales)
        else:
            self._use_post_scales = self._use_pre_scales

        self.calibration_gate = {
            "pre_bias": self._use_pre_scales,
            "post_bias": self._use_post_scales,
        }

    @staticmethod
    def _row_sig(row: dict) -> tuple:
        return (
            row["coil"],
            round(float(row["drive"]), 4),
            tuple(sorted((k, round(float(v), 4)) for k, v in row["settings"].items() if v != 0.0)),
            bool(row["up"]),
        )

    @classmethod
    def load(cls, level: str, model_dir: Path | None = None, prefix: str = "ml_") -> "TitanMLRuntime":
        base = model_dir if model_dir is not None else _resolve_model_dir()
        path = base / f"{prefix}{level}.json"
        return cls(json.loads(path.read_text()))

    def warm_start(self, rows: list[dict], bounds: np.ndarray) -> np.ndarray | None:
        if len(rows) != len(ph.design_v2(self.level)):
            return None
        f = _extract_warmstart_features(rows, self.nom_ref)
        fn = (f - self._ws_mu) / self._ws_sd
        x_pred = fn @ self._ws_coef.T + self._ws_int
        return np.clip(x_pred, -bounds, bounds)

    def bias_fn(self, good_xy: list[dict], x_s1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        shifts = np.zeros((len(good_xy), 2), dtype=float)
        sigmas = np.zeros((len(good_xy), 2), dtype=float)
        if not self._bias_frames:
            return shifts, sigmas
        # Need Stage-1 ray prediction only on gated frames
        m_pred = None
        for i, row in enumerate(good_xy):
            idx = self._row_sig_to_idx.get(self._row_sig(row))
            if idx is None or str(idx) not in self._bias_frames:
                continue
            spec = self._bias_frames[str(idx)]
            if spec["mode"] == "const":
                shifts[i] = np.asarray(spec["shift"], dtype=float)
            else:
                if m_pred is None:
                    m_pred = ph.TitanModelV2(self.level)
                xy_p = m_pred.predict_xy(x_s1, [row])[0]
                fv = _frame_bias_features(xy_p, float(row.get("radius_um", 100.0)), x_s1, spec["active_idx"])
                f_mu = np.asarray(spec["f_mu"], dtype=float)
                f_sd = np.asarray(spec["f_sd"], dtype=float)
                coef = np.asarray(spec["coef"], dtype=float)
                inter = np.asarray(spec["intercept"], dtype=float)
                raw_sh = ((fv - f_mu) / f_sd) @ coef.T + inter
                # Conservative clip at 2.5 * raw_rms so extrapolated shifts can never blow up
                cap = max(5.0, 2.5 * float(spec["raw_rms"]))
                norm = float(np.linalg.norm(raw_sh))
                shifts[i] = raw_sh * min(1.0, cap / max(norm, 1e-9))
            # Propagate OOF residual uncertainty of the discrepancy model
            sigmas[i] = np.minimum(10.0, 0.5 * np.asarray(spec["oof_std"], dtype=float))
        return shifts, sigmas

    def _calibrate_with(
        self,
        scales: dict[str, float] | None,
        keys: list[tuple[str, str]],
        std_raw: np.ndarray,
        diag: dict,
    ) -> np.ndarray:
        rms = max(float(diag.get("xy_rms", 1.0)), float(diag.get("au_rms") or 1.0))
        rms_guard = max(1.0, min(1.35, rms / 1.35))
        if scales is None:
            return np.minimum(1.0, (1.6 * rms_guard) * std_raw)
        mult = np.array([scales.get(_param_group(n, k), 1.45) * rms_guard for n, k in keys], dtype=float)
        return np.minimum(1.0, mult * std_raw)

    def calibrate_sigma(
        self,
        keys: list[tuple[str, str]],
        x_hat: np.ndarray,
        std_raw: np.ndarray,
        diag: dict,
    ) -> np.ndarray:
        return self._calibrate_with(self._scales if self._use_pre_scales else None, keys, std_raw, diag)

    def calibrate_sigma_post_bias(
        self,
        keys: list[tuple[str, str]],
        x_hat: np.ndarray,
        std_raw: np.ndarray,
        diag: dict,
    ) -> np.ndarray:
        return self._calibrate_with(self._post_bias_scales if self._use_post_scales else None, keys, std_raw, diag)


def _post_bias_oof_worker(args: tuple[str, int, list[float], list[dict], dict, dict]) -> dict:
    """Run strict Leave-One-Column-Out post-ML-2 fit on a prior-sampled NominalModel column."""
    level, syn_id, x_true_list, rows, loo_bias_frames, nom_ref = args
    ph.ensure_setup()
    dummy_bundle = {
        "level": level,
        "nom_ref": nom_ref,
        "warm_starter": {"mu": [0.0], "sd": [1.0], "coef": [[0.0]], "intercept": [0.0]},
        "discrepancy_surrogate": {"frames": loo_bias_frames},
        "uncertainty_calibrator": {"scales": {}},
    }
    rt = TitanMLRuntime(dummy_bundle)
    m = ph.TitanModelV2(level)
    _, diag = m.fit_v2(rows, use_au=True, use_radius=True, bias_fn=rt.bias_fn)
    x_true = np.asarray(x_true_list, dtype=float)
    x_hat = np.asarray(diag["x_hat"], dtype=float)
    std_raw = np.array([diag["sigma_over_prior"][f"{n}.{k}"] for n, k in m.keys], dtype=float)
    return {
        "syn_id": syn_id,
        "converged": bool(diag["converged"]),
        "err_over_sp": np.abs(x_hat - x_true).tolist(),
        "std_raw": std_raw.tolist(),
    }


def _eval_ml_worker(args: tuple[str, int, str, bool]) -> dict:
    """Strictly paired evaluation of pure physics vs ML ablations on the EXACT SAME measurements.json."""
    import protocol as pr

    level, seed, cohort, resume = args
    pr.assert_not_reserved_holdout(level, seed)
    ph.ensure_setup()
    run_dir = pr.RUN_DIR / cohort / level / str(seed)
    rec = json.loads((run_dir / "measurements.json").read_text())
    ml = TitanMLRuntime.load(level)
    m = ph.TitanModelV2(level)

    configs = [
        ("physics_v2_pure", dict(bias_fn=None, warm_start_fn=None, sigma_calibrator=None)),
        ("ml_bias_only", dict(bias_fn=ml.bias_fn, warm_start_fn=None, sigma_calibrator=None)),
        ("ml_cal_only", dict(bias_fn=None, warm_start_fn=None, sigma_calibrator=ml.calibrate_sigma)),
        ("ml_bias_cal", dict(bias_fn=ml.bias_fn, warm_start_fn=None, sigma_calibrator=ml.calibrate_sigma_post_bias)),
        ("ml_full", dict(bias_fn=ml.bias_fn, warm_start_fn=ml.warm_start, sigma_calibrator=ml.calibrate_sigma_post_bias)),
    ]
    arms = {}
    for name, kw in configs:
        adir = run_dir / name
        adir.mkdir(parents=True, exist_ok=True)
        sub_p, fit_p, ev_p = adir / "submission.json", adir / "fit.json", adir / "practice.json"
        if resume and sub_p.exists() and fit_p.exists() and ev_p.exists():
            sub = json.loads(sub_p.read_text())
            diag = json.loads(fit_p.read_text())
            ev = json.loads(ev_p.read_text())
            fit_s = 0.0
        else:
            t0 = time.monotonic()
            sub, diag = m.fit_v2(rec["rows"], use_au=True, use_radius=True, **kw)
            fit_s = round(time.monotonic() - t0, 2)
            sub.update(team="TitanNextML", level=level, seed=seed, acquisitions=rec["acquisitions"])
            sub_p.write_text(json.dumps(sub, indent=2, allow_nan=False))
            fit_p.write_text(json.dumps(diag, indent=2, allow_nan=False))
            ev = ph.evaluate_practice(sub)
            ev_p.write_text(json.dumps(ev, indent=2, allow_nan=False))
        id_cnt = {c: sum(1 for v in sub["identifiability"].values() if v == c) for c in ("well", "coarse", "not")}
        arms[name] = {
            "arm": name,
            "level": level,
            "seed": seed,
            "fit_s": fit_s,
            "converged": bool(diag["converged"]),
            "nfev": int(diag["nfev"]),
            "init_source": diag["initialization"]["source"],
            "total": round(float(ev["total"]), 5),
            "accuracy": round(float(ev["accuracy"]), 5),
            "interval": round(float(ev["interval"]), 5),
            "coverage": round(float(ev["coverage"]), 4),
            "mean_abs_z": round(float(ev["mean_abs_z"]), 3),
            "identifiability": id_cnt,
            "bound_hits": diag["bound_hits"],
        }
    return {"level": level, "seed": seed, "arms": arms}


def _summarize_paired(results: list[dict]) -> dict:
    paired = {}
    for arm in ("ml_bias_only", "ml_cal_only", "ml_bias_cal", "ml_full"):
        dt = [r["arms"][arm]["total"] - r["arms"]["physics_v2_pure"]["total"] for r in results]
        da = [r["arms"][arm]["accuracy"] - r["arms"]["physics_v2_pure"]["accuracy"] for r in results]
        di = [r["arms"][arm]["interval"] - r["arms"]["physics_v2_pure"]["interval"] for r in results]
        dn = [r["arms"][arm]["nfev"] - r["arms"]["physics_v2_pure"]["nfev"] for r in results]
        paired[arm] = {
            "mean_delta_total": round(float(np.mean(dt)), 5),
            "mean_delta_accuracy": round(float(np.mean(da)), 5),
            "mean_delta_interval": round(float(np.mean(di)), 5),
            "mean_delta_nfev": round(float(np.mean(dn)), 2),
            "wins_total": int(sum(1 for d in dt if d > 0)),
            "losses_total": int(sum(1 for d in dt if d < 0)),
        }
    return paired


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["train", "eval", "benchmark"], required=True)
    ap.add_argument("--level", choices=["L2", "L3"], required=True)
    ap.add_argument("--cohort", choices=["dev12", "dev12_v3", "legacy4"], default="dev12")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-warm", type=int, default=240)
    ap.add_argument("--n-cam", type=int, default=16)
    ap.add_argument("--prefix", default="ml_", help="Model file prefix (e.g. ml_v4_)")
    ap.add_argument("--resume", action="store_true", help="Reuse completed arm JSONs when present")
    args = ap.parse_args()

    if args.action == "train":
        train_ml_bundle(
            args.level,
            n_warm_synth=args.n_warm,
            n_cam_synth=args.n_cam,
            workers=min(args.workers, 3),
            model_prefix=args.prefix,
        )
    else:
        import bench as bn
        import protocol as pr

        proto = pr.load_protocol()
        seeds = (proto["dev_L2"] if args.level == "L2" else proto["dev_L3"]) if args.cohort in ("dev12", "dev12_v3") else proto["legacy_dev_regression"]
        for s in seeds:
            pr.assert_not_reserved_holdout(args.level, s)
        t0 = time.monotonic()
        results = []
        out_path = pr.OUT_DIR / f"ml_paired_{args.cohort}_{args.level}.json"
        with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as pool:
            futs = {pool.submit(_eval_ml_worker, (args.level, s, args.cohort, args.resume)): s for s in seeds}
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                results.sort(key=lambda r: seeds.index(r["seed"]))
                s_str = " | ".join(
                    f"{k}: tot={v['total']:.4f}(acc={v['accuracy']:.4f},itv={v['interval']:.4f},cov={v['coverage']:.3f},nfev={v['nfev']})"
                    for k, v in res["arms"].items()
                )
                print(f"[ML-eval {args.level} {len(results):2d}/{len(seeds)}] seed={res['seed']:3d} -> {s_str}", flush=True)
                summary = bn.summarize_results(results)
                paired = _summarize_paired(results)
                out = {
                    "level": args.level,
                    "cohort": args.cohort,
                    "seeds": seeds,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "summary": summary,
                    "paired_vs_pure_physics": paired,
                    "results": results,
                }
                out_path.write_text(json.dumps(out, indent=2) + "\n")
        print("\n=== PAIRED ML SUMMARY ===", flush=True)
        print(json.dumps({"summary": summary, "paired_vs_pure_physics": paired}, indent=2), flush=True)


if __name__ == "__main__":
    main()
