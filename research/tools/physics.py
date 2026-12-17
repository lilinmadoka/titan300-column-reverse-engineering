"""Physics-informed experimental design, blind image feature extraction, and
two-stage inverse solver for Titan 300 L2 and L3 columns.

Public oracle / ColumnClient API only. Never accesses hidden truth or seed IDs
during acquisition or fitting.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracle_compat as oc  # noqa: E402

LENSES = (
    "diffraction_lens",
    "intermediate_lens",
    "projector_lens_1",
    "projector_lens_2",
)
COILS = ("image_deflector_upper", "image_deflector_lower")
ANCHOR = "beam_deflector_lower"
REFERENCE = "beam_deflector_upper"
C1, C2, C3, MINI, OBJ = (
    "c1_lens",
    "c2_lens",
    "c3_lens",
    "mini_condenser",
    "objective_lens",
)
GUN = "gun_deflector"
BEAM = (REFERENCE, ANCHOR)
ALL = (C1, C2, C3, MINI, OBJ, *LENSES)
DRIVES = (*COILS, *BEAM, GUN)

# Direct-trace fallback ray cap in public ColumnOracle (oracle.py: MAX_DIRECT_CAMERA_RAYS).
DIRECT_RAY_CAP = 8192.0
# Official budget unit: max(1, floor(exposure_s / 5)) / sqrt(binning) full acquisitions per image.
EXPOSURE_UNIT_S = 5.0


def acquisition_cost(exposure_s: float = 0.01, binning: int = 8) -> float:
    """Official full-acquisition budget cost of one camera image."""
    n = max(1, int(math.floor(float(exposure_s) / EXPOSURE_UNIT_S + 1e-9)))
    return n / math.sqrt(int(binning))


def ensure_setup() -> None:
    oc.setup_oracle_paths()


def detect_direct_fallback(image: np.ndarray, radius_um: float | None = None) -> tuple[bool, float]:
    """Detect oracle DIRECT_8192 Monte Carlo fallback strictly from the public camera image.

    When polynomial mapB fails its 1.5 um residual threshold on a wide/aberrated spot,
    the oracle traces at most 8192 rays weighted by w = electrons / 8192 (~100-2000).
    This leaves three unmistakable public-image signatures:
      1) At most 8192 nonzero pixels (<= 8192 rays cannot hit > 8192 pixels).
      2) No single-electron halo pixels (min_nz >= 0.35 * w).
      3) A substantial fraction of single-ray hit pixels near 1*w (avoiding false positives
         on tight 14M-electron POLY discs whose pixels all exceed 10*w).
    Returns (is_direct, n_eff).
    """
    arr = np.asarray(image)
    cnt = int(arr.sum())
    if cnt <= 20000:
        return False, float(max(cnt, 1))
    if radius_um is not None and radius_um < 150.0:
        return False, float(cnt)
    nz = arr[arr > 0]
    n_nz = int(nz.size)
    if n_nz == 0 or n_nz > int(DIRECT_RAY_CAP) or n_nz < 30:
        return False, float(cnt)
    w = cnt / DIRECT_RAY_CAP
    if w <= 10.0:
        return False, float(cnt)
    min_nz = int(nz.min())
    p10 = float(np.percentile(nz, 10))
    single_ray_frac = float(((nz >= 0.45 * w) & (nz <= 1.65 * w)).mean())
    sparse_direct = (min_nz >= 0.35 * w) and (p10 <= 2.5 * w) and (single_ray_frac >= 0.12)
    # Dense DIRECT_8192 check (medium discs 150-600 um where multiple rays hit each pixel):
    # Interior adjacent-pixel Fano factor Var/Mean ~= 1 for POLY (w=1) vs 1+w (~70) for DIRECT_8192.
    dense_direct = False
    if not sparse_direct and min_nz >= 0.35 * w:
        a = arr.astype(float, copy=False)
        thr = 0.25 * float(np.median(nz))
        m = a > thr
        mh = m[:, :-1] & m[:, 1:]
        mv = m[:-1, :] & m[1:, :]
        diffs, means = [], []
        if int(mh.sum()) >= 8:
            diffs.append((a[:, :-1][mh] - a[:, 1:][mh]) ** 2)
            means.append(0.5 * (a[:, :-1][mh] + a[:, 1:][mh]))
        if int(mv.sum()) >= 8:
            diffs.append((a[:-1, :][mv] - a[1:, :][mv]) ** 2)
            means.append(0.5 * (a[:-1, :][mv] + a[1:, :][mv]))
        if diffs:
            d = np.concatenate(diffs)
            mu = np.concatenate(means)
            med_abs = float(np.median(np.sqrt(d)))
            fano_rob = ((med_abs / 0.67449) ** 2) / (2.0 * max(float(np.median(mu)), 1e-9))
            dense_direct = fano_rob > max(15.0, 0.45 * w)
    is_direct = sparse_direct or dense_direct
    return bool(is_direct), (DIRECT_RAY_CAP if is_direct else float(cnt))


def extract_centroid_v2(
    shot: dict,
    *,
    is_direct_override: bool | None = None,
    n_eff_override: float | None = None,
) -> dict:
    """Extract beam centroid, spot radius, DIRECT_8192 flag, and calibrated MC sigma."""
    image = np.asarray(shot["image"], dtype=float)
    pitch = float(shot["pixel_size_m"]) * 1e6
    cnt = float(image.sum())
    if cnt < 5000:
        raise ValueError("Insufficient beam on camera")

    xy, vars_ax = [], []
    for axis, sign in [(0, 1), (1, -1)]:
        p = image.sum(axis=axis) / cnt
        if p[:2].sum() + p[-2:].sum() > 1e-4:
            raise ValueError("Clipped beam")
        x = sign * pitch * (np.arange(len(p)) + 0.5 - len(p) / 2.0)
        mu = float(p @ x)
        var_ax = float(p @ ((x - mu) ** 2))
        xy.append(mu)
        vars_ax.append(var_ax)

    radius_um = float(math.sqrt(max(1.0, 2.0 * (vars_ax[0] + vars_ax[1] - pitch**2 / 6.0))))
    if is_direct_override is not None and n_eff_override is not None:
        is_direct, n_eff = bool(is_direct_override), max(1.0, float(n_eff_override))
    else:
        is_direct, n_eff = detect_direct_fallback(image, radius_um=radius_um)

    sigma = []
    for mu, var_ax in zip(xy, vars_ax):
        sig_stat = math.sqrt(max(var_ax / n_eff, 0.0))
        # Exact smooth uniform-pixel quantization std (pitch/sqrt(12) for 1-pixel focused spots, decaying smoothly)
        quant = (pitch / math.sqrt(12.0)) * math.exp(-0.5 * var_ax / max((0.45 * pitch) ** 2, 1e-9))
        sigma.append(float(math.sqrt(sig_stat**2 + quant**2 + 0.12**2 + (0.00035 * mu) ** 2)))

    return {
        "xy_um": xy,
        "sigma_um": sigma,
        "radius_um": radius_um,
        "counts": int(round(cnt)),
        "is_direct": is_direct,
        "n_eff": float(n_eff),
    }


def _window_centroid(
    image: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    win_um: float,
    n_eff_scale: float,
    pitch: float,
) -> dict | None:
    ix = np.where(np.abs(xs - cx) <= win_um)[0]
    iy = np.where(np.abs(ys - cy) <= win_um)[0]
    if ix.size < 3 or iy.size < 3:
        return None
    sub = image[np.ix_(iy, ix)]
    cnt = float(sub.sum())
    if cnt < 2000.0:
        return None
    px = sub.sum(axis=0) / cnt
    py = sub.sum(axis=1) / cnt
    edge_frac = float(px[0] + px[-1] + py[0] + py[-1])
    mx = float(px @ xs[ix])
    my = float(py @ ys[iy])
    vx = float(px @ ((xs[ix] - mx) ** 2))
    vy = float(py @ ((ys[iy] - my) ** 2))
    r_um = float(math.sqrt(max(1.0, 2.0 * (vx + vy - pitch**2 / 6.0))))
    n_eff_win = max(1.0, cnt / max(n_eff_scale, 1.0))
    sx = float(math.sqrt(vx / n_eff_win + 0.15**2 + (0.00025 * mx) ** 2))
    sy = float(math.sqrt(vy / n_eff_win + 0.15**2 + (0.00025 * my) ** 2))
    return {
        "xy": [mx, my],
        "sigma": [sx, sy],
        "radius_um": r_um,
        "counts": int(round(cnt)),
        "edge_frac": edge_frac,
    }


def extract_au_spots_blind(
    shot: dict,
    *,
    is_direct_override: bool | None = None,
    n_eff_override: float | None = None,
) -> dict:
    """100% blind 5-spot Au {200} Bragg diffraction detector for specimen_in=True, drive=0 frames."""
    image = np.asarray(shot["image"], dtype=float)
    pitch = float(shot["pixel_size_m"]) * 1e6
    npx = image.shape[0]
    half = npx * pitch / 2.0
    xs = (np.arange(npx) + 0.5) * pitch - half
    ys = half - (np.arange(npx) + 0.5) * pitch
    total_cnt = float(image.sum())
    if total_cnt < 20000.0:
        raise ValueError("Insufficient specimen-in beam on camera")

    if is_direct_override is not None and n_eff_override is not None:
        is_direct, n_eff_total = bool(is_direct_override), max(1.0, float(n_eff_override))
    else:
        is_direct, n_eff_total = detect_direct_fallback(image, radius_um=500.0)
    w_scale = total_cnt / max(n_eff_total, 1.0)

    c_mask_x = np.abs(xs) <= 1500.0
    c_mask_y = np.abs(ys) <= 1500.0
    sub_c = image[np.ix_(c_mask_y, c_mask_x)]
    if sub_c.sum() < 5000.0:
        raise ValueError("Missing central beam near optical axis")
    iy0, ix0 = np.unravel_index(int(np.argmax(sub_c)), sub_c.shape)
    cx0 = float(xs[c_mask_x][ix0])
    cy0 = float(ys[c_mask_y][iy0])
    c_feat = _window_centroid(image, xs, ys, cx0, cy0, 600.0, w_scale, pitch)
    if c_feat is None:
        raise ValueError("Failed central spot centroid")
    c0 = np.array(c_feat["xy"], dtype=float)
    r_center = c_feat["radius_um"]

    blk = 8 if npx % 8 == 0 else 4
    small = image.reshape(npx // blk, blk, npx // blk, blk).sum(axis=(1, 3))
    xs_s = xs.reshape(npx // blk, blk).mean(axis=1)
    ys_s = ys.reshape(npx // blk, blk).mean(axis=1)
    XX, YY = np.meshgrid(xs_s, ys_s)
    rr = np.hypot(XX - c0[0], YY - c0[1])
    margin = max(450.0, 2.5 * r_center)
    inner_mask = max(650.0, 3.2 * r_center)
    valid = (
        (rr >= inner_mask)
        & (np.abs(XX) <= half - margin)
        & (np.abs(YY) <= half - margin)
    )
    masked = np.where(valid, small, 0.0)
    if masked.max() <= 0:
        raise ValueError("No Au {200} satellite found inside camera bounds")
    py_i, px_i = np.unravel_index(int(np.argmax(masked)), masked.shape)
    v1 = np.array([xs_s[px_i] - c0[0], ys_s[py_i] - c0[1]], dtype=float)
    dist = float(np.linalg.norm(v1))
    if dist < 650.0:
        raise ValueError(f"Au satellite too close to center ({dist:.1f} um)")

    v2 = np.array([-v1[1], v1[0]], dtype=float)
    cand_offsets = [v1, -v1, v2, -v2]
    win1 = min(1800.0, 0.32 * dist)
    sats = []
    for off in cand_offsets:
        est = c0 + off
        if abs(est[0]) > half - 200.0 or abs(est[1]) > half - 200.0:
            raise ValueError("Au satellite clipped near camera border")
        f1 = _window_centroid(image, xs, ys, float(est[0]), float(est[1]), win1, w_scale, pitch)
        if f1 is None:
            raise ValueError("Missing one of four Au {200} satellites")
        win2 = min(win1, max(280.0, 4.5 * f1["radius_um"]))
        f2 = _window_centroid(image, xs, ys, f1["xy"][0], f1["xy"][1], win2, w_scale, pitch)
        if f2 is None or f2["edge_frac"] > 0.025:
            raise ValueError("Au satellite refinement failed or clipped")
        sats.append(f2)

    pts = np.array([s["xy"] for s in sats], dtype=float)
    d1 = 0.5 * (pts[0] - pts[1])
    d2 = 0.5 * (pts[2] - pts[3])
    n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
    mid1 = 0.5 * (pts[0] + pts[1]) - c0
    mid2 = 0.5 * (pts[2] + pts[3]) - c0
    cos_ang = abs(float(d1 @ d2)) / max(n1 * n2, 1e-9)
    rel_len = abs(n1 - n2) / max(0.5 * (n1 + n2), 1e-9)
    if cos_ang > 0.08 or rel_len > 0.08:
        raise ValueError(f"Au square symmetry check failed (cos={cos_ang:.3f}, rel={rel_len:.3f})")
    if max(np.linalg.norm(mid1), np.linalg.norm(mid2)) > max(300.0, 0.08 * n1):
        raise ValueError("Au satellites not centered on central beam")

    sig_pts = np.array([s["sigma"] for s in sats], dtype=float)
    r_sat = float(np.mean([s["radius_um"] for s in sats]))
    # Systematic floor matching directly measured 0.15-1.5 um predict_au residual across Au frames
    sys_floor = math.hypot(0.45, 0.0009 * r_sat)
    sig_d1 = np.hypot(0.5 * np.hypot(sig_pts[0], sig_pts[1]), sys_floor)
    sig_d2 = np.hypot(0.5 * np.hypot(sig_pts[2], sig_pts[3]), sys_floor)
    if is_direct:
        sig_d1 = np.hypot(sig_d1, 0.015 * r_sat)
        sig_d2 = np.hypot(sig_d2, 0.015 * r_sat)

    return {
        "center_um": c_feat["xy"],
        "center_radius_um": r_center,
        "satellites_um": pts.tolist(),
        "au_pair1_um": d1.tolist(),
        "au_pair2_um": d2.tolist(),
        "au_sigma1_um": sig_d1.tolist(),
        "au_sigma2_um": sig_d2.tolist(),
        "sat_radius_um": r_sat,
        "sat_counts": [s["counts"] for s in sats],
        "is_direct": is_direct,
        "counts": int(round(total_cnt)),
    }


def _base_design(level: str) -> list[dict]:
    """Base free-lens & upstream current excitation plan for L2 and L3."""
    l3 = level == "L3"
    gun = 1.1 if l3 else 1.5
    rows: list[dict] = []

    def add(coil: str, d: float, settings: dict, up: bool = False) -> None:
        rows.append({"coil": coil, "drive": d, "settings": settings, "up": up})

    for c in DRIVES:
        add(c, gun if c == GUN else 5.0, {})
    for n in LENSES:
        for v in (0.38, 0.66, 0.88):
            for c in COILS:
                add(c, 4.0, {n: v})
            add(ANCHOR, 2.0, {n: v})
        add(REFERENCE, 2.0, {n: 0.66})
        add(GUN, gun, {n: 0.66})
        if l3:
            add(COILS[0], 4.0, {n: 0.88}, True)
    for v in (0.08, 0.14, 0.21):
        for c in BEAM:
            add(c, 4.0, {OBJ: v})
    for v in (0.7, 1.45, 1.9):
        for c in BEAM:
            add(c, 7.0, {MINI: v})
        add(GUN, gun, {MINI: v})
    for v in (0.35, 0.65, 0.95, 1.25, 1.55):
        add(GUN, gun, {C3: v})
    for n, v in [(C3, 1.3), (MINI, 1.6), (OBJ, 0.16)]:
        add(GUN if n == C3 else REFERENCE, gun if n == C3 else 4.0, {n: v}, True)
        add(GUN if n == C3 else REFERENCE, gun if n == C3 else 4.0, {n: v})
    if l3:
        for i, j in [
            (0.25, 0),
            (0.43, 0),
            (0.72, 0),
            (0.9, 0),
            (1.1, 0),
            (1.32, 0),
            (1.55, 0),
            (0, 0.5),
            (0, 1.2),
            (0, 1.8),
            (0.37, 0.7),
            (0.55, 1.25),
            (0.84, 1.55),
            (1.25, 1.6),
        ]:
            add(GUN, 0.0, {C1: i, C2: j})
        for i, j in [(0.72, 0), (0, 1.8), (0.55, 1.25)]:
            add(GUN, 0.0, {C1: i, C2: j}, True)
    return rows


def _is_tight_spot(settings: dict) -> bool:
    """Identify tight focused spots (radius < 65 um) where binning=1 halves pixel quantization error."""
    active = {k: round(float(v), 4) for k, v in settings.items() if float(v) != 0.0}
    if active == {"projector_lens_2": 0.38}:
        return True
    if active in ({MINI: 1.45}, {MINI: 1.6}, {C3: 0.65}):
        return True
    if active == {C3: 0.95, OBJ: 0.14}:
        return True
    return False


def _is_direct_prone(settings: dict) -> bool:
    """Settings that can trigger DIRECT_8192 fallback and benefit from 2-shot MC burst averaging."""
    active = {k: round(float(v), 4) for k, v in settings.items() if float(v) != 0.0}
    for ln in ("intermediate_lens", "projector_lens_1", "projector_lens_2"):
        if active.get(ln, 0.0) >= 0.85:
            return True
    if active == {"projector_lens_1": 0.66}:
        return True
    return False


def design_v2(level: str) -> list[dict]:
    """v4 targeted high-sampling experimental design for L2 and L3:
      - ALL base C1=0, C2=0 frames with safe gun drive 0.70 + adaptive binning=1 ONLY on the ~10
        tight focused spots (halves quantization error while keeping binning=2 fast on wide frames).
      - Unlocks ALL verified non-caustic radius_um settings for BOTH L2 and L3 (0.06%-0.30% accuracy)
        plus 10 clean moderate-excitation POLY downstream/condenser frames.
      - Expands Specimen-IN Au {200} Bragg anchors to 27 verified POLY=True single/paired/triple-lens
        settings (38 for L3 with 11 bidirectional up=True hysteresis pairs), each averaged across
        reps=4 independent MC shots (hits oracle._maps() cache; 2x lower shot noise, zero extra fit cost).
      - For L3: adds exact zero-field reference current row + 34 verified non-crossover C1/C2 current
        points + 12 bidirectional up=True current pairs (cost=0.25 eq/frame, noiseless to 1e-16) and
        extra C3/C2/MINI/OBJ compound hysteresis pairs with reps=2.

    Total full-acquisition cost: ~8% (L2) and ~13% (L3) of the 3000 full-acquisition budget.
    """
    if level not in ("L2", "L3"):
        raise ValueError(f"Expected L2 or L3, got {level}")
    l3 = level == "L3"

    rows: list[dict] = []
    seen_rad_keys: set[tuple] = set()

    def _claim_radius(settings: dict, up: bool) -> bool:
        """Enable use_radius once per unique non-caustic (settings, up) pair to avoid double-counting."""
        active = tuple(sorted((k, round(float(v), 4)) for k, v in settings.items() if float(v) != 0.0))
        if any(v >= 0.85 for k, v in active if k in LENSES):
            return False
        if active == ((OBJ, 0.21),) or active == ((OBJ, 0.14),):
            return False
        key = (active, bool(up))
        if key in seen_rad_keys:
            return False
        seen_rad_keys.add(key)
        return True

    for r in _base_design(level):
        settings = dict(r["settings"])
        drive = float(r["drive"])
        if not l3:
            settings[C1] = 0.0
            settings[C2] = 0.0
            if r["coil"] == GUN and drive > 0.70:
                drive = 0.70
        elif r["coil"] == GUN and drive > 0.70 and settings.get(C1, 0.0) == 0.0 and settings.get(C2, 0.0) == 0.0:
            drive = 0.70
        kind = "current" if drive == 0.0 else "centroid"
        use_rad = False
        if kind == "centroid" and not _is_tight_spot(settings) and not _is_direct_prone(settings):
            use_rad = _claim_radius(settings, bool(r["up"]))
        row_out = {
            "kind": kind,
            "specimen": False,
            "coil": r["coil"],
            "drive": drive,
            "settings": settings,
            "up": bool(r["up"]),
            "use_radius": use_rad,
            "reps": 2 if (kind == "centroid" and _is_direct_prone(settings)) else 1,
        }
        if kind == "centroid" and _is_tight_spot(settings):
            row_out["binning"] = 1
        rows.append(row_out)

    def add_xy(
        coil: str,
        drive: float,
        settings: dict,
        up: bool = False,
        use_radius: bool = False,
        reps: int = 1,
        row_binning: int | None = None,
    ) -> None:
        item = {
            "kind": "centroid",
            "specimen": False,
            "coil": coil,
            "drive": float(drive),
            "settings": dict(settings),
            "up": bool(up),
            "use_radius": bool(use_radius),
            "reps": int(reps),
        }
        if row_binning is not None:
            item["binning"] = int(row_binning)
        elif _is_tight_spot(settings):
            item["binning"] = 1
        rows.append(item)

    def add_au(settings: dict, up: bool = False, reps: int = 4) -> None:
        rows.append(
            {
                "kind": "au",
                "specimen": True,
                "coil": GUN,
                "drive": 0.0,
                "settings": {C1: 0.0, C2: 0.0, **settings},
                "up": bool(up),
                "use_radius": False,
                "reps": int(reps),
            }
        )

    def add_cur(settings: dict, up: bool = False) -> None:
        rows.append(
            {
                "kind": "current",
                "specimen": False,
                "coil": GUN,
                "drive": 0.0,
                "settings": dict(settings),
                "up": bool(up),
                "use_radius": False,
                "reps": 1,
            }
        )

    # 2. Paired-lens & clean moderate-excitation POLY scans (all C1=0, C2=0)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 0.95, MINI: 1.45}, up=False, use_radius=True)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.25, MINI: 1.45}, up=False, use_radius=True)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 0.95, OBJ: 0.14}, up=False)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.25, OBJ: 0.14}, up=False, use_radius=True)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.55, "diffraction_lens": 0.56}, up=False)
    add_xy(REFERENCE, 2.0, {C1: 0.0, C2: 0.0, MINI: 1.45, OBJ: 0.14}, up=False)
    add_xy(REFERENCE, 2.0, {C1: 0.0, C2: 0.0, MINI: 1.90, OBJ: 0.14}, up=False)
    add_xy(ANCHOR, 2.0, {C1: 0.0, C2: 0.0, MINI: 1.45, OBJ: 0.14}, up=False)
    add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, MINI: 1.45, "diffraction_lens": 0.56}, up=False, use_radius=True)
    # Extra clean POLY non-DIRECT frames for downstream lenses + condenser z_mm leverage
    add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.50}, up=False, use_radius=True, reps=2)
    add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_2": 0.66}, up=False, use_radius=False, reps=2)
    add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "intermediate_lens": 0.54}, up=False, use_radius=True, reps=2)
    add_xy(COILS[1], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.50}, up=False, reps=2)
    add_xy(COILS[1], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_2": 0.66}, up=False, reps=2)
    add_xy(COILS[1], 2.5, {C1: 0.0, C2: 0.0, "intermediate_lens": 0.54}, up=False, reps=2)
    add_xy(ANCHOR, 2.0, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.50}, up=False, reps=2)
    add_xy(ANCHOR, 2.0, {C1: 0.0, C2: 0.0, "projector_lens_2": 0.66}, up=False, reps=2)
    add_xy(ANCHOR, 2.0, {C1: 0.0, C2: 0.0, "intermediate_lens": 0.54}, up=False, reps=2)
    # Clean moderate-excitation POLY centroid+radius frames breaking downstream & C3 z_mm correlations
    add_xy(COILS[0], 3.0, {C1: 0.0, C2: 0.0, "diffraction_lens": 0.50}, up=False, use_radius=True)
    add_xy(COILS[1], 3.0, {C1: 0.0, C2: 0.0, "diffraction_lens": 0.50}, up=False)
    add_xy(COILS[0], 3.0, {C1: 0.0, C2: 0.0, "intermediate_lens": 0.46}, up=False, use_radius=True)
    add_xy(COILS[0], 3.0, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.44}, up=False, use_radius=True)
    add_xy(COILS[1], 3.0, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.44}, up=False)
    add_xy(COILS[0], 3.0, {C1: 0.0, C2: 0.0, "projector_lens_2": 0.56}, up=False, use_radius=True)
    add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_2": 0.74}, up=False, use_radius=True)
    add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, OBJ: 0.11}, up=False, use_radius=True)
    add_xy(REFERENCE, 5.0, {C1: 0.0, C2: 0.0, MINI: 1.10}, up=False, use_radius=True)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 0.80}, up=False, use_radius=True)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.10}, up=False, use_radius=True)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.40}, up=False, use_radius=True)

    if l3:
        # Exact drive=0 zero-field reference current row so i0 matches paraxial ref_row to 1e-16
        add_cur({}, up=False)

        # High-leverage bidirectional hysteresis scans for MINI, C3, PROJ1, PROJ2, INTERM
        add_xy(REFERENCE, 7.0, {C1: 0.0, C2: 0.0, MINI: 1.90}, up=True)
        add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, MINI: 1.45, "diffraction_lens": 0.56}, up=True)
        add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.55}, up=True, use_radius=True, reps=2)
        add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.25, OBJ: 0.14}, up=True, use_radius=True, reps=2)
        add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.55, "diffraction_lens": 0.56}, up=True, use_radius=True, reps=2)
        add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.50}, up=True, reps=2)
        add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_2": 0.66}, up=True, reps=2)
        add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "intermediate_lens": 0.54}, up=True, reps=2)

        # 3. L3 upstream C1 / C2 + gun_deflector centroid & radius frames (away from c1=0.4 caustic!)
        add_xy(GUN, 0.55, {C1: 0.65, C2: 0.0}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.85, C2: 0.0}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 1.05, C2: 0.0}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 1.30, C2: 0.0}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 1.05, C2: 0.0}, up=True, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 0.50}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 0.85}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 1.15}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 1.50}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 1.80}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 1.15}, up=True, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 1.50}, up=True, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.70, C2: 1.20}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.90, C2: 1.50}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.70, C2: 0.0, C3: 1.25}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 1.05, C2: 0.0, C3: 1.25}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 1.00, C3: 1.25}, up=False, use_radius=True)
        add_xy(GUN, 0.55, {C1: 0.0, C2: 1.50, C3: 1.25}, up=False, use_radius=True)

        # 3b. L3 compound-magnifier & bidirectional hysteresis frames (reps=2 on high-leverage C3/C2 pairs)
        for up_flag in (False, True):
            add_xy(GUN, 0.70, {C1: 0.75, C2: 1.55, OBJ: 0.14}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.75, C2: 1.55, "diffraction_lens": 0.50}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.85}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.75, "projector_lens_2": 0.60}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.60, C3: 1.75, "projector_lens_2": 0.66}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.55, C3: 1.60, "intermediate_lens": 0.56}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.45, C3: 1.55, "diffraction_lens": 0.56}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.60, C3: 1.60, MINI: 1.80}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.25, MINI: 1.85, "projector_lens_2": 0.66}, up=up_flag, use_radius=True, reps=2)
            # Extra C3-hysteresis targeting pairs (breaks c3_lens.hysteresis CRB from 0.204 -> <0.05)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.40, MINI: 1.80}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.55, OBJ: 0.12}, up=up_flag, use_radius=True, reps=2)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.60, C3: 1.40, "diffraction_lens": 0.50}, up=up_flag, use_radius=True, reps=2)
            # Upper-deflector + MINI=1.95 + downstream magnifier pairs
            add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, MINI: 1.95, "projector_lens_2": 0.66}, up=up_flag, use_radius=False)
            add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, MINI: 1.95, "diffraction_lens": 0.56}, up=up_flag, use_radius=False)
            add_xy(REFERENCE, 3.0, {C1: 0.0, C2: 0.0, MINI: 1.95, "projector_lens_1": 0.52}, up=up_flag, use_radius=False)
            add_xy(REFERENCE, 5.0, {C1: 0.0, C2: 0.0, MINI: 1.95, "intermediate_lens": 0.56}, up=up_flag, use_radius=False)
            # Safe non-crossover high-excitation current ratios (0.25 eq/frame, noiseless to 1e-16)
            add_cur({C1: 0.0, C2: 1.95}, up=up_flag)
            add_cur({C1: 0.65, C2: 1.85}, up=up_flag)
            add_cur({C1: 0.80, C2: 1.90}, up=up_flag)
            add_cur({C1: 1.00, C2: 1.90}, up=up_flag)

        # 3c. v4 expanded non-crossover C1/C2 exact-current grid (verified across +-2.3sigma columns,
        # log(I/I0) <= 1.85; costs only 0.25 full acq each -> pins all 9 C1/C2/c2_aperture parameters!)
        for c1v, c2v in [
            (0.15, 0.0), (0.22, 0.0), (0.65, 0.0), (0.80, 0.0), (1.00, 0.0),
            (1.20, 0.0), (1.45, 0.0), (1.70, 0.0), (1.90, 0.0),
            (0.0, 0.35), (0.0, 0.75), (0.0, 1.00), (0.0, 1.40), (0.0, 1.60), (0.0, 1.90),
            (0.20, 0.50), (0.20, 1.00),
            (0.60, 0.60), (0.60, 1.00), (0.60, 1.50),
            (0.75, 0.50), (0.75, 1.00), (0.75, 1.50),
            (0.95, 0.60), (0.95, 1.10), (0.95, 1.50),
            (1.15, 0.50), (1.15, 1.10), (1.15, 1.55),
            (1.40, 0.60), (1.40, 1.20), (1.40, 1.75),
            (1.65, 0.80), (1.65, 1.45),
        ]:
            add_cur({C1: c1v, C2: c2v}, up=False)
        # Bidirectional up=True exact-current pairs for C1 and C2 hysteresis
        for c1v, c2v in [
            (0.22, 0.0), (0.80, 0.0), (1.20, 0.0), (1.70, 0.0),
            (0.0, 1.00), (0.0, 1.60), (0.0, 1.90),
            (0.60, 1.50), (0.95, 1.50), (1.40, 1.20),
        ]:
            add_cur({C1: c1v, C2: c2v}, up=True)

    # 4. 27 verified 100%-POLY Specimen-IN Au {200} Bragg Anchors (reps=4 -> 2x lower MC noise!)
    # Every setting passed +-2.3sigma prior bounds with |p| in [1200, 23000] um and B_res < 1 um.
    au_anchors = [
        {},
        {"diffraction_lens": 0.38},
        {"diffraction_lens": 0.48},
        {"diffraction_lens": 0.56},
        {"intermediate_lens": 0.38},
        {"intermediate_lens": 0.46},
        {"intermediate_lens": 0.54},
        {"projector_lens_1": 0.38},
        {"projector_lens_1": 0.44},
        {"projector_lens_1": 0.50},
        {"projector_lens_2": 0.52},
        {"projector_lens_2": 0.58},
        {"projector_lens_2": 0.66},
        {"projector_lens_2": 0.72},
        {OBJ: 0.06},
        {OBJ: 0.10},
        {OBJ: 0.08, "diffraction_lens": 0.45},
        {OBJ: 0.08, "intermediate_lens": 0.45},
        {"diffraction_lens": 0.45, "intermediate_lens": 0.45},
        {"diffraction_lens": 0.35, "intermediate_lens": 0.50},
        {"diffraction_lens": 0.52, "intermediate_lens": 0.35},
        {"intermediate_lens": 0.45, "projector_lens_1": 0.45},
        {"intermediate_lens": 0.45, "projector_lens_2": 0.56},
        {"projector_lens_1": 0.45, "projector_lens_2": 0.55},
        {"projector_lens_1": 0.38, "projector_lens_2": 0.62},
        {"diffraction_lens": 0.35, "intermediate_lens": 0.35, "projector_lens_1": 0.35},
        {"intermediate_lens": 0.35, "projector_lens_1": 0.35, "projector_lens_2": 0.50},
    ]
    for s in au_anchors:
        add_au(s, up=False, reps=4)
    if l3:
        for s in [
            {"diffraction_lens": 0.48},
            {"diffraction_lens": 0.56},
            {"intermediate_lens": 0.46},
            {"intermediate_lens": 0.54},
            {"projector_lens_1": 0.44},
            {"projector_lens_1": 0.50},
            {"projector_lens_2": 0.58},
            {"projector_lens_2": 0.66},
            {"projector_lens_2": 0.72},
            {OBJ: 0.10},
            {OBJ: 0.08, "diffraction_lens": 0.45},
        ]:
            add_au(s, up=True, reps=4)

    return rows


def set_controls_v2(col, level: str, row: dict) -> None:
    col.reset()
    col.set_specimen(bool(row.get("specimen", False)))
    for n in ALL if level == "L3" or C1 in row["settings"] else ALL[2:]:
        v = float(row["settings"].get(n, 0.0))
        if v:
            col.set_lens(n, 0.0 if row["up"] else 2.0)
        col.set_lens(n, v)
    col.set_deflector(row["coil"], float(row["drive"]), 0.0)


def choose_exposure_and_binning(row: dict, binning: int = 2) -> tuple[float, int]:
    """Select dose below MAX_ELECTRONS=1e6 so POLY frames stay at exact w=1.0 without excess rays.

    - kind=='current': beam_current_A is deterministic in oracle.py (independent of exposure/binning);
      use minimal exposure_s=1e-7, binning=16 for instant readout.
    - kind=='au': C1=C2=0 gives ~15 nA -> exposure_s=1.0e-5 yields ~940k electrons (~60k/satellite, w=1.0).
    - kind=='centroid': respects per-row binning override (e.g. binning=1 on tight focused spots).
    """
    kind = row["kind"]
    if kind == "current":
        return 1e-7, 16
    use_bin = int(row.get("binning", binning))
    if kind == "au":
        return 1.0e-5, use_bin
    c1_val = float(row["settings"].get(C1, 0.0))
    c2_val = float(row["settings"].get(C2, 0.0))
    if c1_val == 0.0 and c2_val == 0.0:
        return 6.0e-6, use_bin
    if c1_val == 0.0:
        return 4.0e-6, use_bin
    return 4.5e-5, use_bin


def observe_v2(col, row: dict, level: str, binning: int = 2) -> dict:
    """Acquire one setting (with optional multi-shot MC burst averaging `reps`) and extract blind features."""
    set_controls_v2(col, level, row)
    exp_s, use_bin = choose_exposure_and_binning(row, binning=binning)
    frame_cost = acquisition_cost(exp_s, use_bin)
    kind = row["kind"]
    reps = 1 if kind == "current" else max(1, int(row.get("reps", 1)))

    img_sum: np.ndarray | None = None
    pixel_size_m = 0.0
    total_cost = 0.0
    current_val = 0.0
    reps_acquired = 0
    is_direct_any = False
    n_eff_total = 0.0
    last_err: str | None = None

    for _ in range(reps):
        try:
            shot = col.acquire(exposure_s=exp_s, binning=use_bin)
        except Exception as exc:
            last_err = f"acquire_error: {type(exc).__name__}: {exc}"
            break
        reps_acquired += 1
        total_cost += float(shot["cost"]) if "cost" in shot else frame_cost
        current_val = float(shot["beam_current_A"])
        if kind == "current":
            break
        arr = np.asarray(shot["image"], dtype=float)
        pixel_size_m = float(shot["pixel_size_m"])
        is_d, n_eff_k = detect_direct_fallback(arr, radius_um=500.0 if kind == "au" else None)
        is_direct_any = is_direct_any or bool(is_d)
        n_eff_total += float(n_eff_k)
        if img_sum is None:
            img_sum = arr.copy()
        else:
            img_sum += arr

    if reps_acquired == 0:
        return dict(row) | {
            "exposure_s": float(exp_s),
            "binning": int(use_bin),
            "reps": int(reps),
            "reps_acquired": 0,
            "cost": 0.0,
            "current": 0.0,
            "rejected": last_err or "acquire_error: unknown",
        }

    out = dict(row) | {
        "exposure_s": float(exp_s),
        "binning": int(use_bin),
        "reps": int(reps),
        "reps_acquired": int(reps_acquired),
        "cost": float(total_cost),
        "current": float(current_val),
    }
    if kind == "current":
        return out
    summed_shot = {"image": img_sum, "pixel_size_m": pixel_size_m}
    if kind == "au":
        try:
            return out | extract_au_spots_blind(
                summed_shot,
                is_direct_override=is_direct_any,
                n_eff_override=n_eff_total,
            )
        except ValueError as exc:
            return out | {"rejected": str(exc)}
    try:
        return out | extract_centroid_v2(
            summed_shot,
            is_direct_override=is_direct_any,
            n_eff_override=n_eff_total,
        )
    except ValueError as exc:
        return out | {"rejected": str(exc)}


def collect_v2(col, directory: Path, binning: int = 2, overwrite: bool = False) -> dict:
    """Run full v4 acquisition schedule on a fresh L2/L3 simulation and persist incrementally."""
    start = col.state()
    level = start["level"]
    schedule = design_v2(level)
    info = col.info() if hasattr(col, "info") else {}
    budget = info.get("budget")
    planned_images = sum(1 if r["kind"] == "current" else max(1, int(r.get("reps", 1))) for r in schedule)
    planned_cost = sum(
        (1 if r["kind"] == "current" else max(1, int(r.get("reps", 1))))
        * acquisition_cost(*choose_exposure_and_binning(r, binning=binning))
        for r in schedule
    )
    if start["acquisitions"] != 0:
        raise ValueError("Requires a fresh simulation with 0 prior acquisitions")
    if budget is not None:
        server_uses_full_acq = "budget_used" in start or "budget_used" in info
        needed = planned_cost if server_uses_full_acq else float(planned_images)
        if needed > float(budget) + 1e-9:
            raise ValueError(f"Insufficient remaining budget: need {needed:.3f}, budget {budget}")
    directory.mkdir(parents=True, exist_ok=overwrite)
    record = {
        "version": "titan_next_v4",
        "level": level,
        "seed": start["seed"],
        "binning": binning,
        "acquisitions": 0,
        "images": 0,
        "budget_used": 0.0,
        "budget_source": "server" if ("budget_used" in start or "budget_used" in info) else "client_formula",
        "rows": [],
    }
    local_budget_used = 0.0
    t0 = time.monotonic()
    try:
        for i, row in enumerate(schedule):
            prev_acq = record["acquisitions"]
            reps_planned = 1 if row["kind"] == "current" else max(1, int(row.get("reps", 1)))
            obs = observe_v2(col, row, level, binning=binning)
            st = col.state()
            delta_acq = int(st["acquisitions"]) - prev_acq
            if (st["level"], st["seed"]) != (level, start["seed"]) or not (0 <= delta_acq <= reps_planned):
                raise ValueError("Unexpected simulation state")
            if delta_acq > 0:
                frame_cost = float(obs.get("cost", 0.0))
                if frame_cost <= 0.0:
                    frame_cost = delta_acq * acquisition_cost(obs["exposure_s"], obs["binning"])
                    obs["cost"] = frame_cost
                local_budget_used += frame_cost
            record["rows"].append(obs)
            record["acquisitions"] = int(st["acquisitions"])
            record["images"] = int(st["acquisitions"])
            if "budget_used" in st:
                record["budget_used"] = round(float(st["budget_used"]), 6)
                record["budget_source"] = "server"
            else:
                record["budget_used"] = round(local_budget_used, 6)
            if (i + 1) % 30 == 0 or i + 1 == len(schedule):
                (directory / "measurements.json").write_text(
                    json.dumps(record, indent=2, allow_nan=False)
                )
    finally:
        col.reset()
    final_info = col.info() if hasattr(col, "info") else {}
    if "budget_used" in final_info:
        record["budget_used"] = round(float(final_info["budget_used"]), 6)
        record["budget_source"] = "server"
    record["collect_seconds"] = round(time.monotonic() - t0, 2)
    (directory / "measurements.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)
    )
    return record


def _safe_current_start(
    model: "TitanModelV2",
    cur_rows: list[dict],
    measured: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    indices: list[int],
) -> tuple[np.ndarray, dict]:
    """Global 9-parameter nonlinear upstream C1/C2/c2_aperture warm start using exact log_current.

    Prevents single-step linear overshoot across C1/C2 focal crossovers and pins 8/9 upstream
    degrees of freedom (gains, half-widths, hystereses, relative z) to <0.03 sigma in ~4 seconds.
    """
    n_up = len(indices)
    lb_u = lb[indices]
    ub_u = ub[indices]
    # Precompute sparse row dependency masks for C1, C2, c2_aperture
    dep_masks = []
    for idx in indices:
        name = model.keys[idx][0]
        if name == "c2_aperture":
            dep_masks.append(np.ones(len(cur_rows), dtype=bool))
        else:
            dep_masks.append(np.array([bool(r["settings"].get(name)) for r in cur_rows], dtype=bool))

    def _make_subproblem(exact: bool, sig: float, h: float):
        def fun(u):
            x = np.zeros(model.size, dtype=float)
            x[indices] = u
            p = model.log_current_v2(x, cur_rows, exact=exact)
            r = np.where(np.isfinite(p), (p - measured) / sig, 100.0)
            return np.r_[r, u]

        def jac(u):
            x = np.zeros(model.size, dtype=float)
            x[indices] = u
            p0 = model.log_current_v2(x, cur_rows, exact=exact)
            J = np.zeros((len(cur_rows), n_up), dtype=float)
            for k, (idx, mask) in enumerate(zip(indices, dep_masks)):
                if not mask.any():
                    continue
                xp = x.copy()
                xp[idx] += h
                sub = [r for r, b in zip(cur_rows, mask) if b]
                dp = (model.log_current_v2(xp, sub, exact=exact) - p0[mask]) / (h * sig)
                J[mask, k] = np.where(np.isfinite(dp), dp, 0.0)
            return np.vstack([J, np.eye(n_up)])

        return fun, jac

    t0 = time.monotonic()
    fA, jA = _make_subproblem(exact=False, sig=0.02, h=0.003)
    rA = least_squares(fA, np.zeros(n_up), jac=jA, bounds=(lb_u, ub_u), ftol=1e-4, xtol=1e-4, max_nfev=25)
    u_mid = rA.x if (rA.status >= 0 and np.isfinite(rA.x).all()) else np.zeros(n_up)
    fB, jB = _make_subproblem(exact=True, sig=0.0005, h=0.001)
    rB = least_squares(fB, u_mid, jac=jB, bounds=(lb_u, ub_u), ftol=1e-5, xtol=1e-5, max_nfev=30)
    u_sol = rB.x if (rB.status >= 0 and np.isfinite(rB.x).all()) else u_mid

    x_sol = np.zeros(model.size, dtype=float)
    x_sol[indices] = u_sol
    p_sol = model.log_current_v2(x_sol, cur_rows, exact=True)
    p0_nom = model.log_current_v2(np.zeros(model.size), cur_rows, exact=True)
    l2_sol = float(np.linalg.norm(p_sol - measured)) if np.isfinite(p_sol).all() else 1e9
    l2_nom = float(np.linalg.norm(p0_nom - measured)) if np.isfinite(p0_nom).all() else 1e9
    if l2_sol >= l2_nom:
        x_sol = np.zeros(model.size, dtype=float)
        sel = "nominal"
    else:
        sel = "nonlinear_9param"
    return x_sol, {
        "selected": sel,
        "log_current_l2": {"nominal": l2_nom, "nonlinear_9param": l2_sol},
        "nfev": int(rA.nfev + rB.nfev),
        "seconds": round(time.monotonic() - t0, 3),
        "initial_rows": len(cur_rows),
    }


def _match_au_observation(obs: dict, pred4: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Match blindly extracted Au {200} opposite pairs {+-d1, +-d2} to Stage-1 predicted (dx, dy)."""
    d1 = np.asarray(obs["au_pair1_um"], dtype=float)
    d2 = np.asarray(obs["au_pair2_um"], dtype=float)
    s1 = np.asarray(obs["au_sigma1_um"], dtype=float)
    s2 = np.asarray(obs["au_sigma2_um"], dtype=float)
    px, py = pred4[:2], pred4[2:]
    p_norm = float(np.linalg.norm(px))
    if p_norm < 100.0 or not np.isfinite(pred4).all():
        return None

    choices = [
        (d1, d2, s1, s2),
        (d1, -d2, s1, s2),
        (-d1, d2, s1, s2),
        (-d1, -d2, s1, s2),
        (d2, d1, s2, s1),
        (d2, -d1, s2, s1),
        (-d2, d1, s2, s1),
        (-d2, -d1, s2, s1),
    ]
    best_dist = 1e18
    best_pair = None
    for ox, oy, sx, sy in choices:
        err = float(math.hypot(np.linalg.norm(ox - px), np.linalg.norm(oy - py)))
        if err < best_dist:
            best_dist = err
            best_pair = (np.r_[ox, oy], np.r_[sx, sy])
    if best_pair is None or best_dist > 0.25 * math.sqrt(2.0) * p_norm:
        return None
    return best_pair[0], best_pair[1], best_dist / p_norm


def _build_qmc_64() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 64-pt Gauss-Legendre/Hermite quadrature for (U_disk, S_gauss, dE_unit).
    Exact through degree 5 on uniform unit disk U, N(0, I_2) source S, and N(0, 1) energy spread.
    """
    ra = math.sqrt(0.5 * (1.0 - 1.0 / math.sqrt(3.0)))
    rb = math.sqrt(0.5 * (1.0 + 1.0 / math.sqrt(3.0)))
    U8 = np.array(
        [
            [ra, 0.0], [-ra, 0.0], [0.0, ra], [0.0, -ra],
            [rb, 0.0], [-rb, 0.0], [0.0, rb], [0.0, -rb],
        ],
        dtype=float,
    )
    rS = math.sqrt(2.0)
    S4 = np.array([[rS, 0.0], [-rS, 0.0], [0.0, rS], [0.0, -rS]], dtype=float)
    E2 = np.array([-1.0, 1.0], dtype=float)
    u_list, s_list, e_list = [], [], []
    for u in U8:
        for s in S4:
            for e in E2:
                u_list.append(u)
                s_list.append(s)
                e_list.append(e)
    U64 = np.asarray(u_list, dtype=float)
    S64 = np.asarray(s_list, dtype=float)
    E64 = np.asarray(e_list, dtype=float)
    return U64, S64, E64, np.hstack([U64, S64])


_QMC_U64, _QMC_S64, _QMC_E64, _QMC_US64 = _build_qmc_64()

class ColumnModelBase:
    """Self-contained nominal twin base class (supports both `mlm3` and `tem_twin3`, zero `src/` imports)."""

    def __init__(self, level: str):
        ensure_setup()
        NominalModel, CAMERA = oc.import_nominal_model()
        from emtwin.RaySim import Rays

        self.level = level
        self.m = m = NominalModel(level)
        self.keys = sorted(m.base)
        self.prior = np.array(
            [oc.prior_sigma(k, m.public_nominal[n]) for n, k in self.keys],
            dtype=float,
        )
        self.center = np.array(
            [0.00275 if k == "hysteresis" else m.base[n, k] for n, k in self.keys],
            dtype=float,
        )
        self.axis = Rays(
            m.scope.source.z,
            np.zeros((1, 4)),
            np.zeros(1),
            np.ones(1),
            np.zeros((1, 2)),
        )
        self.cam = m.scope.detector(CAMERA).z
        self.ap = m.scope.element("c2_aperture")
        self.size = len(self.keys)

    def set_x(self, x: np.ndarray) -> None:
        self.m.set_params(dict(zip(self.keys, self.center + x * self.prior)))

    def gun_bundle(self):
        from emtwin.RaySim import Rays

        m = self.m
        src = m.scope.source
        # eps_x=1e-8, eps_t=1e-6 avoids ODE rtol cancellation noise on off-axis gun_deflector+C1/C2 rays
        a, ref = m.rs._paraxial_map(src.z, self.ap.z, eps_x=1e-8, eps_t=1e-6)
        if not np.isfinite(a).all():
            c3 = m.lens[C3]
            direction = m.lens_dir[C3]
            m.set_lens(C3, 0.0)
            m._apply_commands()
            a, ref = m.rs._paraxial_map(src.z, self.ap.z, eps_x=1e-8, eps_t=1e-6)
            if direction < 0:
                m.set_lens(C3, 2.0)
            m.set_lens(C3, c3)
            m._apply_commands()
        q = np.vstack([np.eye(4), -np.eye(4)])
        s = q[:, 2:] * 2 * src.virtual_source_size / 2.3548
        aperture = q[:, :2] * self.ap.params["diameter"] / 2
        tilt = np.linalg.solve(a[:2, 2:], (aperture - ref[:2] - s @ a[:2, :2].T).T).T
        return Rays(src.z, np.c_[s, tilt], np.zeros(8), np.ones(8), q[:, :2])

    def depends(self, rows: list[dict], n: str) -> np.ndarray:
        if n in DRIVES:
            return np.array([r["coil"] == n for r in rows])
        if n == "c2_aperture":
            return np.array([r["coil"] == GUN for r in rows])
        return np.array([bool(r["settings"].get(n)) for r in rows])


class TitanModelV2(ColumnModelBase):
    """Public nominal ray-tracing inverse model supporting centroid, Au {200} Bragg,
    spot-radius, and log-current observables, plus optional ML bias, warm-start,
    and uncertainty calibrator hooks.
    """

    def __init__(self, level: str):
        super().__init__(level)
        from emtwin.RaySim import wavelength

        crystal_d_m = oc.import_crystal_d_m()
        self.z_spec = float(self.m.scope.sample.z)
        self.theta_B = float(wavelength(self.m.scope.source.beam_energy) / crystal_d_m)
        self._au_kicks = np.array(
            [[self.theta_B, 0.0], [-self.theta_B, 0.0], [0.0, self.theta_B], [0.0, -self.theta_B]],
            dtype=float,
        )

    def _disk_bundle_4pt(self, cached_ma: tuple[np.ndarray, np.ndarray] | None = None):
        """Exact 4-point uniform-disk cubature (r_c = 1/sqrt(2)) matching 2nd-moment cubic C_s shift."""
        from emtwin.RaySim import Rays

        m = self.m
        src = m.scope.source
        Rap = float(self.ap.params["diameter"]) / 2.0
        r_c = math.sqrt(0.5)
        U4 = np.array([[r_c, 0.0], [-r_c, 0.0], [0.0, r_c], [0.0, -r_c]], dtype=float)
        if cached_ma is not None:
            a, ref = cached_ma
        else:
            a, ref = m.rs._paraxial_map(src.z, self.ap.z, eps_x=1e-8, eps_t=1e-6)
        if not np.isfinite(a).all() or abs(float(np.linalg.det(a[:2, 2:]))) < 1e-12:
            return self.axis
        T4 = np.linalg.solve(a[:2, 2:], (U4 * Rap + self.ap.center[:2] - ref[:2]).T).T
        return Rays(src.z, np.hstack([np.zeros((4, 2)), T4]), np.zeros(4), np.ones(4), U4)

    def predict_xy(self, x: np.ndarray, rows: list[dict]) -> np.ndarray:
        self.set_x(x)
        m = self.m
        free_disk_rays = None
        out = np.zeros((len(rows), 2), dtype=float)
        for i, row in enumerate(rows):
            set_controls_v2(m, self.level, row)
            m._apply_commands()
            if row["coil"] == GUN:
                ray = self.gun_bundle()
            elif float(row["settings"].get(OBJ, 0.0)) != 0.0:
                free_up = (
                    float(row["settings"].get(C1, 0.0)) == 0.0
                    and float(row["settings"].get(C2, 0.0)) == 0.0
                )
                if free_up:
                    if free_disk_rays is None:
                        free_disk_rays = self._disk_bundle_4pt()
                    ray = free_disk_rays
                else:
                    ray = self._disk_bundle_4pt()
            else:
                ray = self.axis
            tr = m.rs.trace(ray, planes=[(self.cam, "camera")], apertures=False)
            out[i] = tr.at("camera")[0][:, :2].mean(0) * 1e6
        return out

    def predict_au(self, x: np.ndarray, au_rows: list[dict]) -> np.ndarray:
        """Trace Au {200} Bragg half-differences using fast analytic-drift 4-pt aperture cubature.

        All Au frames keep C1=C2=C3=MINI=0 (zero upstream lens fields), so src.z -> ap.z -> z_spec
        is exact analytic free-space drift (5x faster than re-tracing upstream vacuum ODEs) while
        capturing the exact 2nd-moment cubic aberration shift 3*C_s*theta_B*<dtheta^2>.
        """
        from emtwin.RaySim import Rays

        self.set_x(x)
        m = self.m
        rs, sc = m.rs, m.scope
        src, ap = sc.source, self.ap
        Rap = float(ap.params["diameter"]) / 2.0
        r_c = math.sqrt(0.5)
        U4 = np.array([[r_c, 0.0], [-r_c, 0.0], [0.0, r_c], [0.0, -r_c]], dtype=float)
        T4 = (U4 * Rap + ap.center[:2]) / max(float(ap.z - src.z), 1e-6)
        dz_spec = float(self.z_spec - src.z)
        sp4_free = np.hstack([T4 * dz_spec, T4])
        sp16_free = np.repeat(sp4_free, 4, axis=0)
        sp16_free[:, 2:] += np.tile(self._au_kicks, (4, 1))
        u16 = np.repeat(U4, 4, axis=0)
        rays16_free = Rays(self.z_spec, sp16_free, np.zeros(16), np.ones(16), u16)
        rays4_src = Rays(src.z, np.hstack([np.zeros((4, 2)), T4]), np.zeros(4), np.ones(4), U4)
        out = np.zeros((len(au_rows), 4), dtype=float)
        for i, row in enumerate(au_rows):
            set_controls_v2(m, self.level, row)
            m._apply_commands()
            if float(row["settings"].get(OBJ, 0.0)) != 0.0:
                # Objective pre-field sits upstream of z_spec: trace 4 rays src.z -> z_spec before Bragg kicks
                sp4_obj = rs.trace(rays4_src, planes=[(self.z_spec, "spec")], apertures=False).at("spec")[0]
                sp16_obj = np.repeat(sp4_obj, 4, axis=0)
                sp16_obj[:, 2:] += np.tile(self._au_kicks, (4, 1))
                rays16 = Rays(self.z_spec, sp16_obj, np.zeros(16), np.ones(16), u16)
            else:
                rays16 = rays16_free
            cam16 = rs.trace(
                rays16,
                planes=[(self.cam, "cam")],
                apertures=False,
            ).at("cam")[0][:, :2] * 1e6
            cam4 = cam16.reshape(4, 4, 2).mean(axis=0)
            out[i, :2] = 0.5 * (cam4[0] - cam4[1])
            out[i, 2:] = 0.5 * (cam4[2] - cam4[3])
        return out

    def predict_radius(self, x: np.ndarray, rad_rows: list[dict]) -> np.ndarray:
        """Trace 4 c2_aperture-rim rays to predict camera spot radius in um."""
        from emtwin.RaySim import Rays

        self.set_x(x)
        m = self.m
        rs, sc = m.rs, m.scope
        src = sc.source
        Rap = float(self.ap.params["diameter"]) / 2.0
        U = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=float)
        pos_ap = U * Rap + self.ap.center[:2]
        rays_free = None
        out = np.full(len(rad_rows), np.nan, dtype=float)
        for i, row in enumerate(rad_rows):
            set_controls_v2(m, self.level, row)
            m._apply_commands()
            c1_off = float(row["settings"].get(C1, 0.0)) == 0.0
            c2_off = float(row["settings"].get(C2, 0.0)) == 0.0
            if c1_off and c2_off and row["coil"] != GUN:
                # Cache the exact C1=C2=0 gun-accelerator paraxial map once across all free-upstream rows
                if rays_free is None:
                    Ma0, refa0 = rs._paraxial_map(src.z, self.ap.z, eps_x=1e-8, eps_t=1e-6)
                    if not np.isfinite(Ma0).all() or abs(float(np.linalg.det(Ma0[:2, 2:]))) < 1e-12:
                        continue
                    T0 = np.linalg.solve(Ma0[:2, 2:], (pos_ap - refa0[:2]).T).T
                    rays_free = Rays(src.z, np.hstack([np.zeros((4, 2)), T0]), np.zeros(4), np.ones(4), U)
                rays = rays_free
            else:
                Ma, refa = rs._paraxial_map(src.z, self.ap.z, eps_x=1e-8, eps_t=1e-6)
                if not np.isfinite(Ma).all() or abs(float(np.linalg.det(Ma[:2, 2:]))) < 1e-12:
                    continue
                T = np.linalg.solve(Ma[:2, 2:], (pos_ap - refa[:2]).T).T
                rays = Rays(src.z, np.hstack([np.zeros((4, 2)), T]), np.zeros(4), np.ones(4), U)
            tr = rs.trace(rays, planes=[(self.cam, "cam")], apertures=False)
            cam = tr.at("cam")[0][:, :2] * 1e6
            if np.isfinite(cam).all():
                c0 = cam.mean(0)
                out[i] = float(math.sqrt(np.mean(np.sum((cam - c0) ** 2, axis=1))))
        return out

    def log_current_v2(self, x: np.ndarray, cur_rows: list[dict], *, exact: bool = False) -> np.ndarray:
        self.set_x(x)
        m = self.m
        data = []
        ref_row = {"kind": "current", "specimen": False, "settings": {}, "drive": 0.0, "coil": GUN, "up": False}
        for row in [ref_row, *cur_rows]:
            set_controls_v2(m, self.level, row)
            m._apply_commands()
            a, _ = m.rs._paraxial_map(m.scope.source.z, self.ap.z, eps_x=1e-8, eps_t=1e-6)
            if not np.isfinite(a).all():
                data.append(np.nan)
            else:
                det = float(np.linalg.det(a[:2, 2:]))
                if exact:
                    # Exact unregularized paraxial beam-current ratio; 1e-5 floor is 10x below kept
                    # non-crossover |det| (>=1e-4) so bias is 0 while preventing infinite-slope pole traps.
                    data.append(-math.log(max(abs(det), 1e-5)))
                else:
                    # Smoothly regularize det=0 focal crossover poles during coarse Stage 1
                    data.append(-0.5 * math.log(det * det + 1e-10))
        arr = np.array(data, dtype=float)
        return arr[1:] - arr[0]

    def predict_exact_maps(
        self,
        x: np.ndarray,
        xy_rows: list[dict],
        au_rows: list[dict],
        rad_rows: list[dict],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate deterministic 64-pt quadrature through public NominalModel._maps() (A and B).

        Temporarily stabilizes _paraxial_map to eps_x=1e-8, eps_t=1e-6 so map A has zero ODE
        step-size hash jitter on off-axis gun_deflector+C1/C2 rows, and blindly estimates the
        per-row oracle hash-jitter amplitude (hash_sig_xy, hash_rad_bad) from |a(1e-9)-a(1e-6)|.
        """
        from emtwin.RaySim import Rays

        self.set_x(x)
        mm = self.m
        if hasattr(mm, "_cache") and isinstance(mm._cache, dict):
            mm._cache.clear()
        p_xy = np.full((len(xy_rows), 2), np.nan, dtype=float)
        hash_sig_xy = np.zeros(len(xy_rows), dtype=float)
        rad_id_map = {id(r): idx for idx, r in enumerate(rad_rows)}
        p_rad = np.full(len(rad_rows), np.nan, dtype=float)
        hash_rad_bad = np.zeros(len(rad_rows), dtype=bool)

        # First measure blind ODE eps_t=1e-9 sensitivity on gun_deflector + C1/C2 rows ONLY
        src = mm.scope.source
        q8 = np.vstack([np.eye(4), -np.eye(4)])
        s8 = q8[:, 2:] * 2.0 * src.virtual_source_size / 2.3548
        ap8 = q8[:, :2] * self.ap.params["diameter"] / 2.0
        orig_pmap = mm.rs._paraxial_map
        for i, row in enumerate(xy_rows):
            if row["coil"] == GUN and (
                float(row["settings"].get(C1, 0.0)) != 0.0
                or float(row["settings"].get(C2, 0.0)) != 0.0
            ):
                set_controls_v2(mm, self.level, row)
                mm._apply_commands()
                a9, ref9 = orig_pmap(src.z, self.ap.z, eps_x=1e-11, eps_t=1e-9)
                a6, ref6 = orig_pmap(src.z, self.ap.z, eps_x=1e-8, eps_t=1e-6)
                if np.isfinite(a9).all() and np.isfinite(a6).all():
                    rel = float(
                        np.linalg.norm(a9[:2, 2:] - a6[:2, 2:])
                        / max(np.linalg.norm(a6[:2, 2:]), 1e-12)
                    )
                    # Also check one tiny gun_deflector z perturbation so random zero-crossings of the
                    # eps_t=1e-9 ODE step-size hash cannot hide an active hash-noise regime.
                    c1_on = float(row["settings"].get(C1, 0.0)) != 0.0
                    if rel > 1e-4 or c1_on:
                        t9 = np.linalg.solve(a9[:2, 2:], (ap8 - ref9[:2] - s8 @ a9[:2, :2].T).T).T
                        t6 = np.linalg.solve(a6[:2, 2:], (ap8 - ref6[:2] - s8 @ a6[:2, :2].T).T).T
                        c9 = mm.rs.trace(Rays(src.z, np.c_[s8, t9], np.zeros(8), np.ones(8), q8[:, :2]), planes=[(self.cam, "cam")], apertures=False).at("cam")[0][:, :2] * 1e6
                        c6 = mm.rs.trace(Rays(src.z, np.c_[s8, t6], np.zeros(8), np.ones(8), q8[:, :2]), planes=[(self.cam, "cam")], apertures=False).at("cam")[0][:, :2] * 1e6
                        jump_um = float(np.linalg.norm(c9.mean(0) - c6.mean(0)))
                        if rel > 1e-4 or jump_um > 1.5:
                            hash_sig_xy[i] = max(8.0 if c1_on else 5.0, 1.5 * jump_um)
                            r_idx = rad_id_map.get(id(row))
                            if r_idx is not None:
                                hash_rad_bad[r_idx] = True
                        elif c1_on:
                            # gun_deflector + C1>0 is always in the ODE hash-noise regime across nearby x
                            hash_sig_xy[i] = 8.0

        # Now evaluate smooth exact maps A + B with stabilized _paraxial_map(eps_x=1e-8, eps_t=1e-6)
        def _smooth_pmap(z0, z1, dE=0.0, eps_x=1e-11, eps_t=1e-9, ref=None):
            return orig_pmap(z0, z1, dE=dE, eps_x=max(eps_x, 1e-8), eps_t=max(eps_t, 1e-6), ref=ref)

        mm.rs._paraxial_map = _smooth_pmap
        try:
            if hasattr(mm, "_cache") and isinstance(mm._cache, dict):
                mm._cache.clear()
            for i, row in enumerate(xy_rows):
                set_controls_v2(mm, self.level, row)
                try:
                    maps = mm._maps()
                except Exception:
                    continue
                A, B = maps["A"], maps["B"]
                dE = _QMC_E64 * maps["sig_E"]
                spec = A(_QMC_US64, dE / A.span)
                if B is None:
                    mm._apply_commands()
                    rays = Rays(mm.scope.sample.z, spec, dE, np.ones(len(spec)), _QMC_U64)
                    cam, alive = mm.rs.trace(rays, planes=[(maps["z_cam"], "cam")], apertures=False).at("cam")
                    cam = cam[alive, :2] * 1e6
                else:
                    cam = B(spec, dE / B.span)[:, :2] * 1e6
                fin = np.isfinite(cam).all(axis=1)
                if int(fin.sum()) >= 32:
                    c = cam[fin]
                    mu = c.mean(0)
                    p_xy[i] = mu
                    r_idx = rad_id_map.get(id(row))
                    if r_idx is not None:
                        p_rad[r_idx] = float(math.sqrt(max(1.0, 2.0 * np.mean(np.sum((c - mu) ** 2, axis=1)))))

            p_au = np.full((len(au_rows), 4), np.nan, dtype=float)
            for i, row in enumerate(au_rows):
                set_controls_v2(mm, self.level, row)
                try:
                    maps = mm._maps()
                except Exception:
                    continue
                A, B = maps["A"], maps["B"]
                dE = _QMC_E64 * maps["sig_E"]
                spec0 = A(_QMC_US64, dE / A.span)
                c4 = np.full((4, 2), np.nan, dtype=float)
                ok4 = True
                for k in range(4):
                    sp_k = spec0.copy()
                    sp_k[:, 2:] += self._au_kicks[k]
                    if B is None:
                        mm._apply_commands()
                        rays = Rays(mm.scope.sample.z, sp_k, dE, np.ones(len(sp_k)), _QMC_U64)
                        cam_k, alive = mm.rs.trace(rays, planes=[(maps["z_cam"], "cam")], apertures=False).at("cam")
                        cam_k = cam_k[alive, :2] * 1e6
                    else:
                        cam_k = B(sp_k, dE / B.span)[:, :2] * 1e6
                    fin = np.isfinite(cam_k).all(axis=1)
                    if int(fin.sum()) < 32:
                        ok4 = False
                        break
                    c4[k] = cam_k[fin].mean(0)
                if ok4:
                    p_au[i, :2] = 0.5 * (c4[0] - c4[1])
                    p_au[i, 2:] = 0.5 * (c4[2] - c4[3])
        finally:
            mm.rs._paraxial_map = orig_pmap
            if hasattr(mm, "_cache") and isinstance(mm._cache, dict):
                mm._cache.clear()
        return p_xy, p_au, p_rad, hash_sig_xy, hash_rad_bad

    def depends_au(self, au_rows: list[dict], name: str) -> np.ndarray:
        if name not in (*LENSES, OBJ):
            return np.zeros(len(au_rows), dtype=bool)
        return np.array([bool(r["settings"].get(name)) for r in au_rows], dtype=bool)

    def depends_rad(self, rad_rows: list[dict], name: str) -> np.ndarray:
        if name == "c2_aperture":
            return np.ones(len(rad_rows), dtype=bool)
        if name in DRIVES:
            return np.array([r["coil"] == name for r in rad_rows], dtype=bool)
        return np.array([bool(r["settings"].get(name)) for r in rad_rows], dtype=bool)

    def _run_opt(
        self,
        fun,
        jac,
        x0: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        max_lin: int = 50,
        max_rob: int = 80,
        tol: float = 1e-5,
    ):
        stages = []

        def run(xi, budget, robust):
            extra = {"loss": "soft_l1", "f_scale": 2.0} if robust else {}
            t0 = time.monotonic()
            res = least_squares(
                fun,
                xi,
                jac=jac,
                bounds=(lb, ub),
                x_scale="jac",
                ftol=tol,
                xtol=tol,
                max_nfev=budget,
                **extra,
            )
            stages.append(
                {
                    "loss": extra.get("loss", "linear"),
                    "status": int(res.status),
                    "nfev": int(res.nfev),
                    "cost": float(res.cost),
                    "optimality": float(res.optimality),
                    "seconds": round(time.monotonic() - t0, 3),
                }
            )
            return res

        lin = run(x0, max_lin, False)
        if max_rob <= 0 or lin.status < 0 or not np.isfinite(lin.x).all():
            return lin, stages
        fit = run(lin.x, max_rob, True)
        if max_rob >= 20 and fit.status == 0 and fit.nfev >= max_rob and np.isfinite(fit.x).all() and np.isfinite(fit.cost):
            fit = run(fit.x, 120, True)
        return fit, stages

    def fit_v2(
        self,
        rows: list[dict],
        *,
        use_au: bool = True,
        use_radius: bool = True,
        use_exact_maps: bool = True,
        bias_fn: Callable[[list[dict], np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        warm_start_fn: Callable[[list[dict], np.ndarray], np.ndarray | None] | None = None,
        sigma_calibrator: Callable[[list[tuple[str, str]], np.ndarray, np.ndarray, dict], np.ndarray] | None = None,
        uncertainty_factor: float = 1.6,
    ) -> tuple[dict, dict]:
        """Two-stage joint physics solver with iterative exact NominalModel._maps() defect correction."""
        good_xy = [r for r in rows if r.get("kind", "centroid") == "centroid" and "xy_um" in r]
        cur_rows = [
            r
            for r in rows
            if r.get("kind", "current" if r.get("drive", 0) == 0 and not r.get("specimen") else "centroid") == "current"
            and r.get("current", 0.0) > 0.0
        ]
        au_raw = [r for r in rows if r.get("kind") == "au" and "au_pair1_um" in r] if use_au else []

        xy_obs = np.array([r["xy_um"] for r in good_xy], dtype=float)
        raw_sig_xy = np.array([r["sigma_um"] for r in good_xy], dtype=float)
        radii_xy = np.array([r["radius_um"] for r in good_xy], dtype=float)
        is_dir_xy = np.array([bool(r.get("is_direct", False)) for r in good_xy], dtype=bool)
        noise_xy = np.hypot(raw_sig_xy, 0.0005 * radii_xy[:, None])
        for i, r in enumerate(good_xy):
            if r["coil"] == GUN:
                c12_off = (r["settings"].get(C1, 0.0) == 0.0) and (r["settings"].get(C2, 0.0) == 0.0)
                rel = 0.0012 if c12_off else 0.0025
                noise_xy[i] = np.hypot(noise_xy[i], rel * max(radii_xy[i], float(np.linalg.norm(xy_obs[i]))))

        currents = np.array([], dtype=float)
        sigma_i = 0.002
        sigma_i_s2 = 0.0005
        if cur_rows:
            # Prefer exact drive=0, all-lenses=0 reference row (matches ref_row in log_current_v2 to 1e-16)
            exact_i0 = [
                r["current"]
                for r in rows
                if not r.get("specimen", False)
                and float(r.get("drive", 0.0)) == 0.0
                and not any(float(v) != 0.0 for v in r["settings"].values())
                and r.get("current", 0.0) > 0.0
            ]
            i0_candidates = exact_i0 or [
                r["current"]
                for r in rows
                if not r.get("specimen", False)
                and not any(float(v) != 0.0 for v in r["settings"].values())
                and r.get("current", 0.0) > 0.0
            ]
            if not i0_candidates:
                raise ValueError("Missing positive zero-field reference current")
            i0 = float(i0_candidates[0])
            # Exclude trivial all-zero reference row from residual equations (log(i0/i0) == 0 identically)
            cur_rows = [r for r in cur_rows if any(float(v) != 0.0 for v in r["settings"].values())]
            raw_cur = np.log(np.array([r["current"] / i0 for r in cur_rows], dtype=float))
            # Strictly exclude focal-crossover vicinity (log(I/I0) > 1.65) so exact Stage-2 log_current
            # never encounters a near-zero det(Ma) infinite-slope pole trap.
            keep_cur = [i for i, lc in enumerate(raw_cur) if np.isfinite(lc) and lc <= 1.65]
            if len(keep_cur) < 6:
                keep_cur = [i for i, lc in enumerate(raw_cur) if np.isfinite(lc) and lc <= 2.5]
            cur_rows = [cur_rows[i] for i in keep_cur]
            currents = raw_cur[keep_cur] if keep_cur else np.array([], dtype=float)

        # Asymmetric physical bounds: hysteresis >= 0.0005 (-1.125 sigma) on bottom, full +2.8 sigma on top!
        lb = np.array([-1.125 if k == "hysteresis" else -2.8 for _, k in self.keys], dtype=float)
        ub = np.array([2.8 for _, k in self.keys], dtype=float)
        bounds = np.minimum(np.abs(lb), np.abs(ub))

        x0 = np.zeros(self.size, dtype=float)
        init_diag: dict = {"source": "nominal"}
        if cur_rows:
            up_idx = [i for i, (n, _) in enumerate(self.keys) if n in (C1, C2, "c2_aperture")]
            x0, cur_info = _safe_current_start(self, cur_rows, currents, lb, ub, up_idx)
            x0 = np.clip(x0, lb, ub)
            init_diag = {"source": "current_start", "current_start": cur_info}

        if warm_start_fn is not None:
            x_ml = warm_start_fn(rows, ub)
            if x_ml is not None and x_ml.shape == (self.size,) and np.isfinite(x_ml).all():
                x_ml = np.clip(x_ml, lb, ub)
                if cur_rows:
                    # Keep the exact global 9-parameter nonlinear upstream current solution for C1/C2/ap
                    x_ml[up_idx] = x0[up_idx]
                e0_xy = ((self.predict_xy(x0, good_xy) - xy_obs) / noise_xy).ravel()
                em_xy = ((self.predict_xy(x_ml, good_xy) - xy_obs) / noise_xy).ravel()
                c0 = float(np.mean(np.minimum(e0_xy**2, 16.0)))
                cm = float(np.mean(np.minimum(em_xy**2, 16.0)))
                if cur_rows:
                    ec0 = (self.log_current_v2(x0, cur_rows) - currents) / sigma_i
                    ecm = (self.log_current_v2(x_ml, cur_rows) - currents) / sigma_i
                    c0 += float(np.mean(np.minimum(ec0**2, 25.0))) if np.isfinite(ec0).all() else 1e6
                    cm += float(np.mean(np.minimum(ecm**2, 25.0))) if np.isfinite(ecm).all() else 1e6
                init_diag["ml_warm_cost"] = {"base": round(c0, 3), "ml": round(cm, 3)}
                if cm < c0:
                    x0 = x_ml
                    init_diag["source"] = "ml_warm_start"

        # --- STAGE 1: Fast coarse specimen-out fit (tol=1e-3, solely for Au peak matching & bias eval) ---
        def fun_s1(x):
            p = self.predict_xy(x, good_xy)
            e = ((p - xy_obs) / noise_xy).ravel()
            if cur_rows:
                lc = self.log_current_v2(x, cur_rows)
                ec = np.where(np.isfinite(lc), (lc - currents) / sigma_i, 100.0)
                return np.r_[e, ec, x]
            return np.r_[e, x]

        def jac_s1(x):
            # Step must exceed emtwin adaptive ODE tolerance (~1e-5) so forward FD stays smooth
            h = 0.003
            p0_xy = self.predict_xy(x, good_xy)
            k0 = self.log_current_v2(x, cur_rows) if cur_rows else np.zeros(0)
            J = np.zeros((len(good_xy), 2, self.size), dtype=float)
            K = np.zeros((len(cur_rows), self.size), dtype=float)
            for i, (n, _) in enumerate(self.keys):
                active = self.depends(good_xy, n)
                d = np.zeros(self.size, dtype=float)
                d[i] = h
                sub = [r for r, b in zip(good_xy, active) if b]
                if sub:
                    J[active, :, i] = (self.predict_xy(x + d, sub) - p0_xy[active]) / (h * noise_xy[active])
                if cur_rows and n in (C1, C2, "c2_aperture"):
                    dk = (self.log_current_v2(x + d, cur_rows) - k0) / (h * sigma_i)
                    K[:, i] = np.where(np.isfinite(dk), dk, 0.0)
            return np.vstack([J.reshape(-1, self.size), K, np.eye(self.size)])

        # Stage 1 only needs coarse alignment (<5% vs 25% Au match gate); 10 linear steps saves ~40s on L3
        s1_fit, s1_stages = self._run_opt(fun_s1, jac_s1, x0, lb, ub, max_lin=10, max_rob=0, tol=5e-3)
        x_s1 = s1_fit.x.copy()

        # Optional state-dependent discrepancy correction (nominal public table OR Track C ML model)
        xy_target = xy_obs.copy()
        noise_xy_s2 = noise_xy.copy()
        b_shift = np.zeros_like(xy_obs)
        b_sigma = np.zeros_like(noise_xy)
        bias_diag = {"applied": False}
        if bias_fn is not None:
            b_shift, b_sigma = bias_fn(good_xy, x_s1)
            xy_target = xy_obs - b_shift
            noise_xy_s2 = np.hypot(noise_xy, b_sigma)
            bias_diag = {
                "applied": True,
                "max_shift_um": float(np.max(np.linalg.norm(b_shift, axis=1))) if len(b_shift) else 0.0,
                "mean_shift_um": float(np.mean(np.linalg.norm(b_shift, axis=1))) if len(b_shift) else 0.0,
            }

        # Match blind Au {200} frames using Stage-1 prediction
        matched_au_rows: list[dict] = []
        au_obs_list: list[np.ndarray] = []
        au_sig_list: list[np.ndarray] = []
        au_rel_errs: list[float] = []
        if au_raw:
            pred_au_s1 = self.predict_au(x_s1, au_raw)
            for row, pred4 in zip(au_raw, pred_au_s1):
                m_res = _match_au_observation(row, pred4)
                if m_res is not None:
                    matched_au_rows.append(row)
                    au_obs_list.append(m_res[0])
                    au_sig_list.append(m_res[1])
                    au_rel_errs.append(m_res[2])

        au_obs = np.array(au_obs_list, dtype=float) if matched_au_rows else np.zeros((0, 4))
        au_sig = np.array(au_sig_list, dtype=float) if matched_au_rows else np.zeros((0, 4))

        # Select clean non-caustic radius_um frames (observed 0.01%-0.64% physical accuracy!)
        rad_rows: list[dict] = []
        rad_obs_list: list[float] = []
        rad_sig_list: list[float] = []
        if use_radius:
            cand_rad = [
                r
                for r in good_xy
                if r.get("use_radius")
                and not r.get("is_direct", False)
                and 40.0 <= float(r.get("radius_um", 0.0)) <= 1500.0
            ]
            if cand_rad:
                r_s1 = self.predict_radius(x_s1, cand_rad)
                for r, rp in zip(cand_rad, r_s1):
                    ro = float(r["radius_um"])
                    if np.isfinite(rp) and 0.80 <= ro / max(rp, 1e-6) <= 1.25:
                        rad_rows.append(r)
                        rad_obs_list.append(ro)
                        active_lenses = {k for k, v in r["settings"].items() if v != 0.0}
                        has_downstream = bool(active_lenses - {C1, C2, C3})
                        rel_rad = 0.006 if has_downstream else 0.004
                        rad_sig_list.append(math.hypot(1.0, rel_rad * ro))
        rad_obs = np.array(rad_obs_list, dtype=float)
        rad_sig = np.array(rad_sig_list, dtype=float)

        au_target = au_obs.copy()
        au_sig_s2 = au_sig.copy()
        rad_target = rad_obs.copy()
        rad_sig_s2 = rad_sig.copy()

        # --- STAGE 2: Full precision joint fit with iterative exact NominalModel._maps() defect correction ---
        def fun_s2(x):
            parts = [((self.predict_xy(x, good_xy) - xy_target) / noise_xy_s2).ravel()]
            if matched_au_rows:
                parts.append(((self.predict_au(x, matched_au_rows) - au_target) / au_sig_s2).ravel())
            if rad_rows:
                rp = self.predict_radius(x, rad_rows)
                er = np.where(np.isfinite(rp), (rp - rad_target) / rad_sig_s2, 50.0)
                parts.append(er)
            if cur_rows:
                lc = self.log_current_v2(x, cur_rows, exact=True)
                ec = np.where(np.isfinite(lc), (lc - currents) / sigma_i_s2, 100.0)
                parts.append(ec)
            parts.append(x)
            return np.concatenate(parts)

        def _jac_s2_impl(x, central: bool):
            h = 0.001 if central else 0.003
            if not central:
                p0_xy = self.predict_xy(x, good_xy)
                p0_au = self.predict_au(x, matched_au_rows) if matched_au_rows else np.zeros((0, 4))
                p0_rad = self.predict_radius(x, rad_rows) if rad_rows else np.zeros(0)
                p0_cur = self.log_current_v2(x, cur_rows, exact=True) if cur_rows else np.zeros(0)
            blocks = []
            J_xy = np.zeros((len(good_xy), 2, self.size), dtype=float)
            J_au = np.zeros((len(matched_au_rows), 4, self.size), dtype=float)
            J_rad = np.zeros((len(rad_rows), self.size), dtype=float)
            J_cur = np.zeros((len(cur_rows), self.size), dtype=float)
            for i, (n, _) in enumerate(self.keys):
                d = np.zeros(self.size, dtype=float)
                d[i] = h
                act_xy = self.depends(good_xy, n)
                if act_xy.any():
                    sub = [r for r, b in zip(good_xy, act_xy) if b]
                    if central:
                        J_xy[act_xy, :, i] = (self.predict_xy(x + d, sub) - self.predict_xy(x - d, sub)) / (
                            2.0 * h * noise_xy_s2[act_xy]
                        )
                    else:
                        J_xy[act_xy, :, i] = (self.predict_xy(x + d, sub) - p0_xy[act_xy]) / (h * noise_xy_s2[act_xy])
                if matched_au_rows:
                    act_au = self.depends_au(matched_au_rows, n)
                    if act_au.any():
                        sub = [r for r, b in zip(matched_au_rows, act_au) if b]
                        if central:
                            J_au[act_au, :, i] = (self.predict_au(x + d, sub) - self.predict_au(x - d, sub)) / (
                                2.0 * h * au_sig_s2[act_au]
                            )
                        else:
                            J_au[act_au, :, i] = (self.predict_au(x + d, sub) - p0_au[act_au]) / (h * au_sig_s2[act_au])
                if rad_rows:
                    act_r = self.depends_rad(rad_rows, n)
                    if act_r.any():
                        sub = [r for r, b in zip(rad_rows, act_r) if b]
                        if central:
                            dr = (self.predict_radius(x + d, sub) - self.predict_radius(x - d, sub)) / (
                                2.0 * h * rad_sig_s2[act_r]
                            )
                        else:
                            dr = (self.predict_radius(x + d, sub) - p0_rad[act_r]) / (h * rad_sig_s2[act_r])
                        J_rad[act_r, i] = np.where(np.isfinite(dr), dr, 0.0)
                if cur_rows and n in (C1, C2, "c2_aperture"):
                    if central:
                        dk = (
                            self.log_current_v2(x + d, cur_rows, exact=True)
                            - self.log_current_v2(x - d, cur_rows, exact=True)
                        ) / (2.0 * h * sigma_i_s2)
                    else:
                        dk = (self.log_current_v2(x + d, cur_rows, exact=True) - p0_cur) / (h * sigma_i_s2)
                    J_cur[:, i] = np.where(np.isfinite(dk), dk, 0.0)
            blocks.append(J_xy.reshape(-1, self.size))
            if matched_au_rows:
                blocks.append(J_au.reshape(-1, self.size))
            if rad_rows:
                blocks.append(J_rad)
            if cur_rows:
                blocks.append(J_cur)
            blocks.append(np.eye(self.size))
            return np.vstack(blocks)

        prev_hash_sig = np.zeros(len(good_xy), dtype=float)
        prev_hash_rad = np.zeros(len(rad_rows), dtype=bool)

        def _apply_exact_map_defect(x_ref: np.ndarray) -> dict:
            t_dc = time.monotonic()
            p_xy_m, p_au_m, p_rad_m, hash_sig_xy, hash_rad_bad = self.predict_exact_maps(
                x_ref, good_xy, matched_au_rows, rad_rows
            )
            np.maximum(prev_hash_sig, hash_sig_xy, out=prev_hash_sig)
            np.logical_or(prev_hash_rad, hash_rad_bad, out=prev_hash_rad)
            p_xy_r = self.predict_xy(x_ref, good_xy)
            ok_xy = np.isfinite(p_xy_m).all(axis=1)
            d_xy = np.where(ok_xy[:, None], p_xy_m - p_xy_r, 0.0)
            xy_target[:] = xy_obs - d_xy - b_shift
            # With exact A+B bias removed, use true uninflated shot noise + blind oracle ODE hash floor + ML residual floor
            pure_sig_xy = np.hypot(
                np.hypot(raw_sig_xy, 0.0003 * radii_xy[:, None]),
                np.hypot(prev_hash_sig[:, None], b_sigma),
            )
            noise_xy_s2[:] = np.where(ok_xy[:, None], pure_sig_xy, noise_xy)
            if matched_au_rows:
                p_au_r = self.predict_au(x_ref, matched_au_rows)
                ok_au = np.isfinite(p_au_m).all(axis=1)
                d_au = np.where(ok_au[:, None], p_au_m - p_au_r, 0.0)
                au_target[:] = au_obs - d_au
            if rad_rows:
                p_rad_r = self.predict_radius(x_ref, rad_rows)
                ok_rad = np.isfinite(p_rad_m) & np.isfinite(p_rad_r) & (~prev_hash_rad)
                d_rad = np.where(ok_rad, p_rad_m - p_rad_r, 0.0)
                rad_target[:] = rad_obs - d_rad
                pure_rad_sig = np.hypot(0.8, 0.0020 * rad_obs)
                rad_sig_s2[:] = np.where(ok_rad, pure_rad_sig, np.where(prev_hash_rad, 1e4, rad_sig))
            return {
                "xy_corrected": int(ok_xy.sum()),
                "hash_inflated_xy": int((prev_hash_sig > 0).sum()),
                "hash_masked_rad": int(prev_hash_rad.sum()),
                "max_d_xy_um": float(np.max(np.linalg.norm(d_xy, axis=1))) if len(d_xy) else 0.0,
                "seconds": round(time.monotonic() - t_dc, 3),
            }

        # Stage 2a: Fast forward-FD ray-traced joint fit -> gets within ~0.1-0.2 sigma of truth
        t_lin = time.monotonic()
        s2_lin = least_squares(
            fun_s2,
            x_s1,
            jac=lambda x: _jac_s2_impl(x, False),
            bounds=(lb, ub),
            x_scale="jac",
            ftol=2e-4,
            xtol=2e-4,
            max_nfev=35,
        )
        s2_stages = [
            {
                "loss": "linear",
                "status": int(s2_lin.status),
                "nfev": int(s2_lin.nfev),
                "cost": float(s2_lin.cost),
                "optimality": float(s2_lin.optimality),
                "seconds": round(time.monotonic() - t_lin, 3),
            }
        ]
        if s2_lin.status < 0 or not np.isfinite(s2_lin.x).all():
            s2_fit = s2_lin
        elif use_exact_maps:
            # Stage 2b Pass 1: Exact NominalModel._maps() defect correction + fast forward-FD soft_l1
            dc1_info = _apply_exact_map_defect(s2_lin.x)
            t_dc1 = time.monotonic()
            s2_dc1 = least_squares(
                fun_s2,
                s2_lin.x,
                jac=lambda x: _jac_s2_impl(x, False),
                bounds=(lb, ub),
                x_scale="jac",
                ftol=1e-4,
                xtol=1e-4,
                max_nfev=35,
                loss="soft_l1",
                f_scale=2.0,
            )
            s2_stages.append(
                {
                    "loss": "soft_l1_dc1",
                    "status": int(s2_dc1.status),
                    "nfev": int(s2_dc1.nfev),
                    "cost": float(s2_dc1.cost),
                    "optimality": float(s2_dc1.optimality),
                    "seconds": round(time.monotonic() - t_dc1, 3),
                    "defect": dc1_info,
                }
            )
            x_dc2_in = s2_dc1.x if (s2_dc1.status >= 0 and np.isfinite(s2_dc1.x).all()) else s2_lin.x
            # Stage 2b Pass 2: Re-evaluate exact A+B defect at converged x -> smooth forward-FD final polish
            dc2_info = _apply_exact_map_defect(x_dc2_in)
            t_dc2 = time.monotonic()
            s2_fit = least_squares(
                fun_s2,
                x_dc2_in,
                jac=lambda x: _jac_s2_impl(x, False),
                bounds=(lb, ub),
                x_scale="jac",
                ftol=2e-5,
                xtol=2e-5,
                max_nfev=40,
                loss="soft_l1",
                f_scale=2.0,
            )
            s2_stages.append(
                {
                    "loss": "soft_l1_dc2",
                    "status": int(s2_fit.status),
                    "nfev": int(s2_fit.nfev),
                    "cost": float(s2_fit.cost),
                    "optimality": float(s2_fit.optimality),
                    "seconds": round(time.monotonic() - t_dc2, 3),
                    "defect": dc2_info,
                }
            )
            bias_diag = {
                "applied": True,
                "mode": "exact_nominal_maps_64pt",
                "passes": [dc1_info, dc2_info],
                "max_shift_um": dc2_info["max_d_xy_um"],
            }
        else:
            t_rob = time.monotonic()
            s2_fit = least_squares(
                fun_s2,
                s2_lin.x,
                jac=lambda x: _jac_s2_impl(x, True),
                bounds=(lb, ub),
                ftol=1e-5,
                xtol=1e-5,
                max_nfev=80,
                loss="soft_l1",
                f_scale=2.0,
            )
            s2_stages.append(
                {
                    "loss": "soft_l1",
                    "status": int(s2_fit.status),
                    "nfev": int(s2_fit.nfev),
                    "cost": float(s2_fit.cost),
                    "optimality": float(s2_fit.optimality),
                    "seconds": round(time.monotonic() - t_rob, 3),
                }
            )

        J_data = s2_fit.jac[: -self.size]
        res_data = s2_fit.fun[: -self.size]
        w_irls = 1.0 / np.sqrt(1.0 + (res_data / 2.0) ** 2)
        info = (J_data * w_irls[:, None]).T @ J_data
        std_raw = np.sqrt(np.diag(np.linalg.inv(info + np.eye(self.size))))
        n_xy = 2 * len(good_xy)
        n_au = 4 * len(matched_au_rows)
        n_rad = len(rad_rows)

        diag_core = {
            "level": self.level,
            "valid_centroids": len(good_xy),
            "direct_8192_centroids": int(is_dir_xy.sum()),
            "au_raw": len(au_raw),
            "au_matched": len(matched_au_rows),
            "au_mean_stage1_rel_err": float(np.mean(au_rel_errs)) if au_rel_errs else None,
            "radius_used": len(rad_rows),
            "current_ratios": len(cur_rows),
            "converged": bool(s2_fit.success),
            "stage1_stages": s1_stages,
            "stage2_stages": s2_stages,
            "nfev": sum(s["nfev"] for s in s1_stages + s2_stages),
            "initialization": init_diag,
            "bias_correction": bias_diag,
            "bound_hits": [f"{n}.{k}" for (n, k), a in zip(self.keys, s2_fit.active_mask) if a],
            "measured_rank": int(np.linalg.matrix_rank(J_data)),
            "xy_rms": float(np.sqrt(np.mean(res_data[:n_xy] ** 2))) if n_xy else 0.0,
            "au_rms": float(np.sqrt(np.mean(res_data[n_xy : n_xy + n_au] ** 2))) if n_au else None,
            "rad_rms": float(np.sqrt(np.mean(res_data[n_xy + n_au : n_xy + n_au + n_rad] ** 2))) if n_rad else None,
            "normalized_median_abs": float(np.median(np.abs(res_data))),
            "sigma_over_prior": {f"{n}.{k}": float(s) for (n, k), s in zip(self.keys, std_raw)},
            "x_hat": s2_fit.x.tolist(),
        }

        if sigma_calibrator is not None:
            std_scaled = sigma_calibrator(self.keys, s2_fit.x, std_raw, diag_core)
        else:
            std_scaled = np.minimum(1.0, uncertainty_factor * std_raw)

        values = self.center + self.prior * s2_fit.x
        estimates, ids = {}, {}
        sigma_cal_over_prior = {}
        for (n, k), v, p, s_raw, s_cal in zip(self.keys, values, self.prior, std_raw, std_scaled):
            s_sub = min(1.0, max(1e-6, float(s_cal)))
            sig = float(p * s_sub)
            ratio = sig / float(p)
            estimates.setdefault(n, {})[k] = [float(v), sig]
            sigma_cal_over_prior[f"{n}.{k}"] = ratio
            # Official posterior identifiability rule: submitted sigma / prior_sigma (<0.10 well, <0.50 coarse, else not)
            ids[f"{n}.{k}"] = "well" if ratio < 0.1 else "coarse" if ratio < 0.5 else "not"
        diag_core["sigma_cal_over_prior"] = sigma_cal_over_prior

        sub = {"estimates": estimates, "identifiability": ids}
        return sub, diag_core


def evaluate_practice(sub: dict) -> dict:
    """Practice-only post-hoc evaluator (never called inside collect or fit)."""
    ensure_setup()
    try:
        from mlm3.column_oracle import ColumnOracle
        from mlm3.column_oracle.score import score
    except ImportError:
        from tem_twin3.column_oracle import ColumnOracle
        from tem_twin3.column_oracle.score import score

    level, seed = sub["level"], int(sub["seed"])
    o = ColumnOracle(level, seed)
    truth, nom = o.truth(), o.nominal()
    res = score(sub, truth, nom)
    covered = []
    z_scores = []
    for r in res["rows"]:
        n, k = r["parameter"].split(".")
        sig = sub["estimates"][n][k][1]
        r["sigma"] = sig
        r["covered"] = abs(r["error"]) <= 2.0 * sig
        covered.append(r["covered"])
        z_scores.append(abs(r["error"]) / max(sig, 1e-12))
    res["coverage"] = float(np.mean(covered))
    res["mean_abs_z"] = float(np.mean(z_scores))
    return res
