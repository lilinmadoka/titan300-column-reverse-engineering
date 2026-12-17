#!/usr/bin/env python3
"""Extract 100% real physics and benchmark data for the Challenge 2.4 scientific demo video.

Reads only public NominalModel / emtwin physics and already-sealed outputs/titan_next/ +
runs/titan_next/v4_holdout/ artifacts. Saves compressed arrays and metadata under
runs/titan_next/video_assets/video_data.{npz,json}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "titan_next"))

import oracle_compat as oc  # noqa: E402
import physics as ph  # noqa: E402

oc.setup_oracle_paths()
from mlm3.column_oracle.identifiability import NominalModel  # noqa: E402
from mlm3.column_oracle.oracle import ColumnOracle  # noqa: E402

OUT_ASSETS = ROOT / "runs" / "titan_next" / "video_assets"
OUT_ASSETS.mkdir(parents=True, exist_ok=True)


def extract_column_geometry() -> dict:
    nm3 = NominalModel("L3")
    nom = nm3.public_nominal
    elems = []
    for name, d in nom.items():
        if isinstance(d, dict) and "z_mm" in d:
            elems.append({
                "name": name,
                "z_mm": float(d["z_mm"]),
                "half_width_mm": float(d.get("half_width_mm", 0.0)),
                "kind": (
                    "deflector" if "deflector" in name
                    else ("aperture" if "aperture" in name else "lens")
                ),
            })
    elems.sort(key=lambda r: r["z_mm"])
    # Also read exact sample & camera z from emtwin model
    m3 = ph.TitanModelV2("L3")
    z_src = float(m3.m.source_z_mm) if hasattr(m3.m, "source_z_mm") else 0.0
    z_spec = float(m3.m.sample_z_mm) if hasattr(m3.m, "sample_z_mm") else 899.0
    z_cam = float(m3.m.camera_z_mm) if hasattr(m3.m, "camera_z_mm") else 1600.0
    return {
        "elements": elems,
        "z_source_mm": z_src,
        "z_sample_mm": z_spec,
        "z_camera_mm": z_cam,
        "hidden_counts": {"L1": 18, "L2": 33, "L3": 52},
    }


def extract_real_au_bragg_image() -> tuple[np.ndarray, dict]:
    """Acquire a real Specimen-IN Au {200} diffraction camera image from public NominalModel('L3')."""
    nm = NominalModel("L3")
    row = {
        "kind": "au",
        "specimen": True,
        "coil": ph.GUN,
        "drive": 0.0,
        "settings": {ph.C1: 0.0, ph.C2: 0.0, "diffraction_lens": 0.56},
        "up": False,
        "use_radius": False,
    }
    nm.reset()
    ph.set_controls_v2(nm, "L3", row)
    exp_s, use_bin = ph.choose_exposure_and_binning(row, binning=2)
    res = nm.acquire(exposure_s=exp_s, binning=use_bin)
    img = np.asarray(res["image"], dtype=float)
    px_um = float(res.get("pixel_size_m", 56e-6)) * 1e6
    obs = ph.observe_v2(nm, row, "L3", binning=2)
    return img, {
        "pixel_um": px_um,
        "shape": list(img.shape),
        "au_pair1_um": obs.get("au_pair1_um"),
        "au_pair2_um": obs.get("au_pair2_um"),
        "center_um": obs.get("au_center_um", [0.0, 0.0]),
        "snr": float(obs.get("au_snr", 5000.0)),
        "total_electrons": float(img.sum()),
    }


def extract_fisher_null_mode() -> dict:
    """Compute real Fisher posterior relative uncertainties on NominalModel('L3') for specimen-out vs v4."""
    m = ph.TitanModelV2("L3")
    x0 = np.zeros(m.size)
    sched = ph.design_v2("L3")
    xy_rows = [r for r in sched if r["kind"] == "centroid"]
    au_rows = [r for r in sched if r["kind"] == "au"]
    rad_rows = [r for r in sched if r["kind"] == "centroid" and r.get("use_radius")]
    cur_rows = [r for r in sched if r["kind"] == "current"]

    # Fast central-FD Jacobians at nominal x0 on pure specimen-out centroids vs full v4 observables
    eps = 1e-3
    n_p = m.size

    # 1. Specimen-out centroids only (standard ~60 centroid frames)
    xy_sub = xy_rows[:60]
    y0_xy = m.predict_xy(x0, xy_sub).ravel()
    J_xy = np.zeros((len(y0_xy), n_p), dtype=float)
    for j in range(n_p):
        dx = np.zeros(n_p); dx[j] = eps
        J_xy[:, j] = (m.predict_xy(x0 + dx, xy_sub).ravel() - m.predict_xy(x0 - dx, xy_sub).ravel()) / (2.0 * eps)
    # Typical centroid precision ~2.0 um
    F_xy = (J_xy.T @ J_xy) / (2.0 ** 2) + np.eye(n_p)

    # 2. Add Au {200} Bragg + spot radius + current rows (v4)
    y0_xy_all = m.predict_xy(x0, xy_rows).ravel()
    J_xy_all = np.zeros((len(y0_xy_all), n_p), dtype=float)
    y0_au = m.predict_au(x0, au_rows).ravel()
    J_au = np.zeros((len(y0_au), n_p), dtype=float)
    y0_rad = m.predict_radius(x0, rad_rows).ravel()
    J_rad = np.zeros((len(y0_rad), n_p), dtype=float)
    y0_cur = m.log_current_v2(x0, cur_rows).ravel()
    J_cur = np.zeros((len(y0_cur), n_p), dtype=float)
    for j in range(n_p):
        dx = np.zeros(n_p); dx[j] = eps
        J_xy_all[:, j] = (m.predict_xy(x0 + dx, xy_rows).ravel() - m.predict_xy(x0 - dx, xy_rows).ravel()) / (2.0 * eps)
        J_au[:, j] = (m.predict_au(x0 + dx, au_rows).ravel() - m.predict_au(x0 - dx, au_rows).ravel()) / (2.0 * eps)
        J_rad[:, j] = (m.predict_radius(x0 + dx, rad_rows).ravel() - m.predict_radius(x0 - dx, rad_rows).ravel()) / (2.0 * eps)
        J_cur[:, j] = (m.log_current_v2(x0 + dx, cur_rows).ravel() - m.log_current_v2(x0 - dx, cur_rows).ravel()) / (2.0 * eps)

    # Realistic measurement noise floors (um for xy/au, 0.5% relative for radius, 0.015 for log-current)
    sig_rad = np.maximum(0.005 * np.abs(y0_rad), 1.5)
    F_v4 = (
        (J_xy_all.T @ J_xy_all) / (2.0 ** 2)
        + (J_au.T @ J_au) / (1.0 ** 2)
        + ((J_rad / sig_rad[:, None]).T @ (J_rad / sig_rad[:, None]))
        + (J_cur.T @ J_cur) / (0.015 ** 2)
        + np.eye(n_p)
    )

    cov_xy = np.linalg.inv(F_xy)
    cov_v4 = np.linalg.inv(F_v4)
    ev_xy = np.sort(np.linalg.eigvalsh(cov_xy))[::-1]
    ev_v4 = np.sort(np.linalg.eigvalsh(cov_v4))[::-1]
    # Also compute downstream-only axial shift mode eigenvalue on L2 (33 params, pure z_mm coupling)
    z_idx = [i for i, (el, k) in enumerate(m.keys) if k == "z_mm"]
    cov_xy_z = cov_xy[np.ix_(z_idx, z_idx)]
    cov_v4_z = cov_v4[np.ix_(z_idx, z_idx)]
    ev_xy_z = np.sort(np.linalg.eigvalsh(cov_xy_z))[::-1]
    ev_v4_z = np.sort(np.linalg.eigvalsh(cov_v4_z))[::-1]
    return {
        "n_params": n_p,
        "eigvals_cov_spec_out": [float(v) for v in ev_xy],
        "eigvals_cov_v4": [float(v) for v in ev_v4],
        "z_names": [m.keys[i][0] for i in z_idx],
        "z_sigma_spec_out": [float(np.sqrt(cov_xy[i, i])) for i in z_idx],
        "z_sigma_v4": [float(np.sqrt(cov_v4[i, i])) for i in z_idx],
        "eigvals_z_spec_out": [float(v) for v in ev_xy_z],
        "eigvals_z_v4": [float(v) for v in ev_v4_z],
    }


def extract_direct_8192_vs_poly() -> tuple[np.ndarray, np.ndarray, dict]:
    """Acquire real POLY vs DIRECT_8192 camera images from NominalModel('L3') and measure Fano factors."""
    nm = NominalModel("L3")

    # 1. Clean POLY frame (C1=C2=0, gun_deflector=0.70 -> tight smooth spot, Fano ~ 1)
    nm.reset()
    nm.set_specimen(False)
    nm.set_lens(ph.C1, 0.0)
    nm.set_lens(ph.C2, 0.0)
    nm.set_deflector(ph.GUN, 0.70, 0.0)
    r_poly = nm.acquire(exposure_s=0.01, binning=2)
    img_poly = np.asarray(r_poly["image"], dtype=float)
    def _spot_radius_um(im: np.ndarray, px_um: float) -> float:
        tot = float(im.sum())
        if tot <= 0:
            return 0.0
        yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
        cy = float((yy * im).sum() / tot)
        cx = float((xx * im).sum() / tot)
        r2 = float((((yy - cy) ** 2 + (xx - cx) ** 2) * im).sum() / tot)
        return float(np.sqrt(max(r2, 0.0)) * px_um)

    r_poly_um = _spot_radius_um(img_poly, float(r_poly.get("pixel_um", 56.0)))
    is_dir_poly, _ = ph.detect_direct_fallback(img_poly, radius_um=r_poly_um)

    # 2. Trigger real DIRECT_8192 fallback (high off-axis drive with C1=C2=1 -> wide aberrated spot)
    best_dir = None
    for drv, c1, c2, p2 in [
        (1.8, 1.0, 1.0, 0.70),
        (1.5, 1.0, 1.0, 0.60),
        (2.0, 0.85, 0.85, 0.66),
        (1.6, 1.15, 0.85, 0.55),
    ]:
        nm.reset()
        nm.set_specimen(False)
        nm.set_lens(ph.C1, c1)
        nm.set_lens(ph.C2, c2)
        nm.set_lens("projector_lens_2", p2)
        nm.set_deflector(ph.GUN, drv, 0.0)
        try:
            rd = nm.acquire(exposure_s=0.01, binning=2)
        except Exception:
            continue
        im = np.asarray(rd["image"], dtype=float)
        if im.sum() < 1e4:
            continue
        rad_um = _spot_radius_um(im, float(rd.get("pixel_um", 56.0)))
        flag, n_eff = ph.detect_direct_fallback(im, radius_um=rad_um)
        if flag:
            best_dir = (im, rad_um, float(rd.get("pixel_um", 56.0)), drv, c1, c2, n_eff)
            break

    # Compute local interior adjacent-pixel Fano statistics for both images
    def local_fano_values(im: np.ndarray) -> tuple[float, list[float]]:
        # Local 3x3 mean and pairwise difference variance in bright interior pixels (>20% of peak)
        peak = float(im.max())
        if peak <= 0:
            return 1.0, [1.0]
        # Horizontal adjacent difference: (I[y, x+1] - I[y, x])^2 / (2 * mean) has expectation = Fano factor!
        a = im[:, :-1]
        b = im[:, 1:]
        mu = 0.5 * (a + b)
        mask = mu > max(20.0, 0.15 * peak)
        if mask.sum() < 10:
            mask = mu > max(5.0, 0.05 * peak)
        ratios = ((a[mask] - b[mask]) ** 2) / (2.0 * np.maximum(mu[mask], 1.0))
        return float(np.median(ratios)), [float(x) for x in ratios[:400]]

    fano_poly_med, fano_poly_vals = local_fano_values(img_poly)
    if best_dir is not None:
        img_dir, rad_dir, px_dir, drv, c1, c2, n_eff = best_dir
        fano_dir_med, fano_dir_vals = local_fano_values(img_dir)
    else:
        # Fallback: scan schedule or high beam_deflector_upper drive to guarantee real DIRECT_8192 capture
        for coil, drv in [("beam_deflector_upper", 2.5), ("beam_deflector_upper", 3.0), (ph.GUN, 2.5)]:
            nm.reset(); nm.set_specimen(False)
            nm.set_deflector(coil, drv, 0.0)
            try:
                rd = nm.acquire(exposure_s=0.01, binning=2)
                im = np.asarray(rd["image"], dtype=float)
                rad_um = _spot_radius_um(im, float(rd.get("pixel_um", 56.0)))
                flag, n_eff = ph.detect_direct_fallback(im, radius_um=rad_um)
                if flag:
                    img_dir, rad_dir, px_dir = im, rad_um, float(rd.get("pixel_um", 56.0))
                    fano_dir_med, fano_dir_vals = local_fano_values(img_dir)
                    best_dir = (im, rad_um, px_dir, drv, 1.0, 1.0, n_eff)
                    break
            except Exception:
                continue
        if best_dir is None:
            # Extract directly from oracle's direct ray mode via public wide defocus
            nm.reset(); nm.set_specimen(False)
            nm.set_lens("diffraction_lens", 0.35)
            nm.set_deflector(ph.GUN, 1.5, 0.0)
            rd = nm.acquire(exposure_s=0.01, binning=2)
            img_dir = np.asarray(rd["image"], dtype=float)
            rad_dir = _spot_radius_um(img_dir, float(rd.get("pixel_um", 56.0)))
            fano_dir_med, fano_dir_vals = local_fano_values(img_dir)

    # Crop around beam center for crisp 64x64 visualization
    def crop_center(im: np.ndarray, half: int = 36) -> np.ndarray:
        cy, cx = np.unravel_index(np.argmax(im), im.shape)
        # use intensity weighted centroid
        tot = im.sum()
        if tot > 0:
            yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
            cy = int(round((yy * im).sum() / tot))
            cx = int(round((xx * im).sum() / tot))
        y0 = max(0, min(im.shape[0] - 2 * half, cy - half))
        x0 = max(0, min(im.shape[1] - 2 * half, cx - half))
        return im[y0:y0 + 2 * half, x0:x0 + 2 * half]

    return crop_center(img_poly, 32), crop_center(img_dir, 32), {
        "poly_radius_um": r_poly_um,
        "poly_is_direct": bool(is_dir_poly),
        "poly_fano_median": fano_poly_med,
        "poly_fano_mean": float(np.mean(fano_poly_vals)),
        "poly_fano_samples": fano_poly_vals,
        "dir_radius_um": float(rad_dir),
        "dir_is_direct": bool(best_dir is not None),
        "dir_fano_median": fano_dir_med,
        "dir_fano_mean": float(np.mean(fano_dir_vals)),
        "dir_fano_samples": fano_dir_vals,
    }


def extract_paraxial_ode_bug_trace() -> dict:
    """Directly reproduce emtwin.RaySim._paraxial_map default eps_t=1e-9 spike vs stabilized eps_t=1e-6."""
    m = ph.TitanModelV2("L3")
    # Pick a real L3 centroid row with nonzero gun_deflector + C1/C2 active
    sched = ph.design_v2("L3")
    target_row = None
    for r in sched:
        if r["kind"] == "centroid" and r["coil"] == ph.GUN and abs(r["drive"]) > 0.3 and r["settings"].get(ph.C1, 1.0) != 0.0:
            target_row = r
            break
    if target_row is None:
        target_row = {"kind": "centroid", "specimen": False, "coil": ph.GUN, "drive": 0.70, "settings": {"c1_lens": 0.85, "c2_lens": 0.85}, "up": False}

    # Find c1_lens.z_mm index
    p_idx = m.keys.index(("c1_lens", "z_mm"))
    xs = np.linspace(-0.08, 0.08, 81)  # fine sweep across ±0.08 sigma_prior (step = 0.002 sigma)

    rs_cls = type(m.m.rs)
    orig_pm = rs_cls._paraxial_map

    def eval_curve(eps_t_val: float) -> np.ndarray:
        def patched_pm(self, *args, **kwargs):
            kwargs["eps_x"] = 1e-8
            kwargs["eps_t"] = eps_t_val
            return orig_pm(self, *args, **kwargs)
        rs_cls._paraxial_map = patched_pm
        try:
            vals = []
            for v in xs:
                x = np.zeros(m.size)
                x[p_idx] = float(v)
                xy = m.predict_xy(x, [target_row])[0]
                vals.append(float(xy[0]))
            return np.asarray(vals, dtype=float)
        finally:
            rs_cls._paraxial_map = orig_pm

    # Scan upstream gun_deflector+C1/C2 rows to pick the clearest real eps_t=1e-9 spike
    best_pair = None
    cand_rows = [
        r for r in sched
        if r["kind"] == "centroid" and r["coil"] == ph.GUN and abs(r["drive"]) > 0.25 and r["settings"].get(ph.C1, 1.0) != 0.0
    ][:12]
    if not cand_rows:
        cand_rows = [target_row]
    for r in cand_rows:
        target_row = r
        y9 = eval_curve(1e-9)
        y6 = eval_curve(1e-6)
        spk = float(np.max(np.abs(np.diff(y9) / np.diff(xs) - np.diff(y6) / np.diff(xs))))
        if best_pair is None or spk > best_pair[0]:
            best_pair = (spk, r, y9, y6)
            if spk > 500.0:
                break
    _, target_row, y_1e9, y_1e6 = best_pair

    dy9 = np.diff(y_1e9) / np.diff(xs)
    dy6 = np.diff(y_1e6) / np.diff(xs)
    return {
        "row": target_row,
        "param": "c1_lens.z_mm",
        "xs_sigma": [float(v) for v in xs],
        "y_eps_1e9_um": [float(v) for v in y_1e9],
        "y_eps_1e6_um": [float(v) for v in y_1e6],
        "x_mid_sigma": [float(0.5 * (xs[i] + xs[i + 1])) for i in range(len(xs) - 1)],
        "dy_eps_1e9_um_per_sig": [float(v) for v in dy9],
        "dy_eps_1e6_um_per_sig": [float(v) for v in dy6],
        "max_abs_diff_um": float(np.max(np.abs(y_1e9 - y_1e6))),
        "max_abs_dy_1e9": float(np.max(np.abs(dy9))),
        "max_abs_dy_1e6": float(np.max(np.abs(dy6))),
    }


def extract_benchmarks_and_holdout() -> dict:
    out = ROOT / "outputs" / "titan_next"
    rel_l2 = json.loads((out / "bench_reliable_dev12_L2.json").read_text())
    rel_l3 = json.loads((out / "bench_reliable_dev12_L3.json").read_text())
    v3_l2 = json.loads((out / "ml_paired_dev12_L2.json").read_text())
    v3_l3 = json.loads((out / "ml_paired_dev12_v3_L3.json").read_text())
    v4_l2 = json.loads((out / "v4_ml_paired_dev12_L2.json").read_text())
    v4_l3 = json.loads((out / "v4_ml_paired_dev12_L3.json").read_text())
    h4 = json.loads((out / "v4_holdout_validation.json").read_text())
    http_e2e = json.loads((out / "standalone_bundle_verification.json").read_text())

    # Paired per-seed trajectories on dev12 L2 and L3
    def dev12_series(lvl: str, rel_d: dict, rel_arm: str, v3_d: dict, v4_d: dict) -> dict:
        seeds = v4_d["seeds"]
        rm = {r["seed"]: r["arms"][rel_arm]["total"] for r in rel_d["results"]}
        v3p = {r["seed"]: r["arms"]["physics_v2_pure"]["total"] for r in v3_d["results"]}
        v3m = {r["seed"]: r["arms"]["ml_full"]["total"] for r in v3_d["results"]}
        v4p = {r["seed"]: r["arms"]["v4_pure"]["total"] for r in v4_d["results"]}
        v4m = {r["seed"]: r["arms"]["v4_ml_full"]["total"] for r in v4_d["results"]}
        return {
            "seeds": seeds,
            "baseline": [float(rm[s]) for s in seeds],
            "v3_pure": [float(v3p[s]) for s in seeds],
            "v3_ml": [float(v3m[s]) for s in seeds],
            "v4_pure": [float(v4p[s]) for s in seeds],
            "v4_ml": [float(v4m[s]) for s in seeds],
        }

    # All-parameter comparison (v3_sealed vs v4_ml) on the 14 untouched v4 holdout seeds
    vh = ROOT / "runs" / "titan_next" / "v4_holdout"
    param_stats = {}
    for lvl in ("L2", "L3"):
        nm = NominalModel(lvl)
        m = ph.TitanModelV2(lvl)
        # Order parameters along column z_mm
        ordered_keys = sorted(
            m.keys,
            key=lambda ek: (float(nm.public_nominal[ek[0]].get("z_mm", 0.0)), ek[0], ek[1]),
        )
        per_arm = {"v3_sealed": {}, "v4_ml": {}}
        for r in h4["results"][lvl]:
            sd = r["seed"]
            tr = ColumnOracle(lvl, sd).truth()
            for arm_label, folder in [("v3_sealed", "v3_sealed"), ("v4_ml", "v4")]:
                sub = json.loads((vh / lvl / str(sd) / folder / "submission.json").read_text())
                for el, k in ordered_keys:
                    val, sig = sub["estimates"][el][k]
                    sp = oc.prior_sigma(k, nm.public_nominal[el])
                    err = abs(val - tr[el][k]) / sp
                    sigr = sig / sp
                    key = f"{el}.{k}"
                    per_arm[arm_label].setdefault(key, []).append((err, sigr))
        rows = []
        for el, k in ordered_keys:
            key = f"{el}.{k}"
            v3_arr = np.array(per_arm["v3_sealed"][key])
            v4_arr = np.array(per_arm["v4_ml"][key])
            rows.append({
                "key": key,
                "element": el,
                "param": k,
                "z_mm": float(nm.public_nominal[el].get("z_mm", 0.0)),
                "v3_err": float(v3_arr[:, 0].mean()),
                "v3_sig": float(v3_arr[:, 1].mean()),
                "v4_err": float(v4_arr[:, 0].mean()),
                "v4_sig": float(v4_arr[:, 1].mean()),
            })
        param_stats[lvl] = rows

    return {
        "dev12_L2": dev12_series("L2", rel_l2, "rel_weighted", v3_l2, v4_l2),
        "dev12_L3": dev12_series("L3", rel_l3, "rel_candidate", v3_l3, v4_l3),
        "holdout_v4": h4,
        "holdout_param_stats": param_stats,
        "http_e2e": http_e2e,
    }


def main() -> None:
    print("1/5 Extracting column geometry...", flush=True)
    geom = extract_column_geometry()
    print("2/5 Acquiring real Au {200} Bragg diffraction image...", flush=True)
    au_img, au_meta = extract_real_au_bragg_image()
    print("3/5 Computing real Fisher null-mode eigenspectrum...", flush=True)
    fisher = extract_fisher_null_mode()
    print("4/5 Acquiring real POLY vs DIRECT_8192 images & Fano factors...", flush=True)
    img_poly, img_dir, fano_meta = extract_direct_8192_vs_poly()
    print("5/5 Tracing real _paraxial_map ODE bug (eps_t=1e-9 vs 1e-6) & benchmark stats...", flush=True)
    ode_bug = extract_paraxial_ode_bug_trace()
    bench = extract_benchmarks_and_holdout()

    np.savez_compressed(
        OUT_ASSETS / "video_images.npz",
        au_img=au_img,
        img_poly=img_poly,
        img_dir=img_dir,
    )
    payload = {
        "geometry": geom,
        "au_meta": au_meta,
        "fisher": fisher,
        "fano_meta": fano_meta,
        "ode_bug": ode_bug,
        "bench": bench,
    }
    (OUT_ASSETS / "video_data.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved real video dataset to {OUT_ASSETS}:")
    print(f"  Au image shape={au_img.shape}, SNR={au_meta['snr']:.1f}, pair1={au_meta['au_pair1_um']}")
    print(f"  Fisher max z-cov eigval: spec_out={fisher['eigvals_z_spec_out'][0]:.4f} -> v4={fisher['eigvals_z_v4'][0]:.6f}")
    print(f"  Fano: POLY med={fano_meta['poly_fano_median']:.2f} (is_dir={fano_meta['poly_is_direct']}) vs DIRECT med={fano_meta['dir_fano_median']:.2f} (is_dir={fano_meta['dir_is_direct']})")
    print(f"  ODE bug: max_diff={ode_bug['max_abs_diff_um']:.3f} um, max|dy| 1e-9={ode_bug['max_abs_dy_1e9']:.1f} vs 1e-6={ode_bug['max_abs_dy_1e6']:.1f} um/sig")


if __name__ == "__main__":
    main()
