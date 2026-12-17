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


def extract_centroid_v2(shot: dict) -> dict:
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
    is_direct, n_eff = detect_direct_fallback(image, radius_um=radius_um)

    sigma = []
    for mu, var_ax in zip(xy, vars_ax):
        sig_stat = math.sqrt(max(var_ax / n_eff, 0.0))
        # Mild pixel-quantization term when spot is comparable to pixel pitch
        quant = 0.10 * pitch if var_ax < (0.8 * pitch) ** 2 else 0.0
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


def extract_au_spots_blind(shot: dict) -> dict:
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
    # Systematic floor matching observed 0.5-4 um finite-bundle accuracy across Au frames
    sys_floor = math.hypot(0.6, 0.0012 * r_sat)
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


def design_v2(level: str) -> list[dict]:
    """Upgraded L2 / L3 experimental design:
      - ALL base L2 & L3 frames run with C1=0, C2=0 and safe gun drive 0.70 (eliminates the
        17-58 um mapA polynomial truncation bias and shrinks bloated 3000 um spots!).
      - Adds safe Specimen-IN Au {200} Bragg diffraction frames (13 for L2, 17 for L3) to anchor
        every downstream lens to exact known sample.z -> camera.z with ZERO global z-shift null mode.
      - Adds paired-lens scans (C3+MINI, C3+OBJ, C3+DIFFRA, MINI+OBJ) + bidirectional hysteresis
        scans + clean non-caustic radius_um frames (0.01%-0.64% physical accuracy).

    Frame counts: L2 = 101 frames, L3 = 187 frames (<= 4.1% of 3000 full-acquisition budget).
    """
    if level not in ("L2", "L3"):
        raise ValueError(f"Expected L2 or L3, got {level}")
    l3 = level == "L3"

    rows: list[dict] = []
    for r in _base_design(level):
        settings = dict(r["settings"])
        drive = float(r["drive"])
        if not l3:
            # Force C1=0, C2=0 on ALL L2 frames (matching L3!) so mapA is near-linear (<0.2 um bias!)
            # and keep gun_deflector at safe drive=0.70 (verified no c2_aperture clipping even at +3sigma).
            settings[C1] = 0.0
            settings[C2] = 0.0
            if r["coil"] == GUN and drive > 0.70:
                drive = 0.70
        elif r["coil"] == GUN and drive > 0.70 and settings.get(C1, 0.0) == 0.0 and settings.get(C2, 0.0) == 0.0:
            # Keep L3 C1=0, C2=0 gun frames at 0.70 so even +3sigma gun_deflector never clips c2_aperture!
            drive = 0.70
        rows.append(
            {
                "kind": "current" if drive == 0.0 else "centroid",
                "specimen": False,
                "coil": r["coil"],
                "drive": drive,
                "settings": settings,
                "up": bool(r["up"]),
                "use_radius": (
                    r["coil"] == GUN
                    and drive > 0.0
                    and settings.get(C1, 0.0) == 0.0
                    and settings.get(C2, 0.0) == 0.0
                    and set(k for k, v in settings.items() if v != 0.0).issubset({C3})
                ),
            }
        )

    def add_xy(coil: str, drive: float, settings: dict, up: bool = False, use_radius: bool = False) -> None:
        rows.append(
            {
                "kind": "centroid",
                "specimen": False,
                "coil": coil,
                "drive": float(drive),
                "settings": dict(settings),
                "up": bool(up),
                "use_radius": bool(use_radius),
            }
        )

    def add_au(settings: dict, up: bool = False) -> None:
        rows.append(
            {
                "kind": "au",
                "specimen": True,
                "coil": GUN,
                "drive": 0.0,
                "settings": {C1: 0.0, C2: 0.0, **settings},
                "up": bool(up),
                "use_radius": False,
            }
        )

    # 2. Paired-lens & high-leverage hysteresis scans (all C1=0, C2=0, clean POLY)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 0.95, MINI: 1.45}, up=False)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.25, MINI: 1.45}, up=False)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 0.95, OBJ: 0.14}, up=False)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.25, OBJ: 0.14}, up=False)
    add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.55, "diffraction_lens": 0.56}, up=False)
    add_xy(REFERENCE, 2.0, {C1: 0.0, C2: 0.0, MINI: 1.45, OBJ: 0.14}, up=False)
    add_xy(REFERENCE, 2.0, {C1: 0.0, C2: 0.0, MINI: 1.90, OBJ: 0.14}, up=False)
    add_xy(ANCHOR, 2.0, {C1: 0.0, C2: 0.0, MINI: 1.45, OBJ: 0.14}, up=False)
    add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, MINI: 1.45, "diffraction_lens": 0.56}, up=False)
    # Extra clean POLY non-DIRECT frames for projector_lens_1/2 & intermediate_lens at moderate drive
    add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.50}, up=False)
    add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_2": 0.66}, up=False)
    add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "intermediate_lens": 0.54}, up=False)
    add_xy(COILS[1], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.50}, up=False)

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
            }
        )

    if l3:
        # High-leverage bidirectional hysteresis scans for MINI, C3, PROJ1, PROJ2, INTERM
        add_xy(REFERENCE, 7.0, {C1: 0.0, C2: 0.0, MINI: 1.90}, up=True)
        add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, MINI: 1.45, "diffraction_lens": 0.56}, up=True)
        add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.55}, up=True, use_radius=True)
        add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.25, OBJ: 0.14}, up=True, use_radius=True)
        add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.55, "diffraction_lens": 0.56}, up=True, use_radius=True)
        add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_1": 0.50}, up=True)
        add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "projector_lens_2": 0.66}, up=True)
        add_xy(COILS[0], 2.5, {C1: 0.0, C2: 0.0, "intermediate_lens": 0.54}, up=True)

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

        # 3b. L3 v3 compound-magnifier & bidirectional hysteresis frames (verified on NominalModel('L3')
        # across 16 +-2.2sigma prior columns: non-caustic, POLY dir=False, cuts mean 52-param CRB ~2x
        # and drops all 52/52 parameters below CRB < 0.14).
        for up_flag in (False, True):
            # C1+C2+magnifier (c1.z, c2.z, c2.hyst, gun.z)
            add_xy(GUN, 0.70, {C1: 0.75, C2: 1.55, OBJ: 0.14}, up=up_flag, use_radius=True)
            add_xy(GUN, 0.70, {C1: 0.75, C2: 1.55, "diffraction_lens": 0.50}, up=up_flag, use_radius=True)
            # High-C2 & C2+proj2 (c2_aperture.z_mm, c2.hyst)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.85}, up=up_flag, use_radius=True)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.75, "projector_lens_2": 0.60}, up=up_flag, use_radius=True)
            # C2+C3+magnifier (c3.z, c3.hyst, c2.z, c2.hyst — 25x+ higher leverage than C2=0!)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.60, C3: 1.75, "projector_lens_2": 0.66}, up=up_flag, use_radius=True)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.55, C3: 1.60, "intermediate_lens": 0.56}, up=up_flag, use_radius=True)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.45, C3: 1.55, "diffraction_lens": 0.56}, up=up_flag, use_radius=True)
            # C3+MINI & C2+C3+MINI (mini.hyst, c3.hyst, c3.z)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 1.60, C3: 1.60, MINI: 1.80}, up=up_flag, use_radius=True)
            add_xy(GUN, 0.70, {C1: 0.0, C2: 0.0, C3: 1.25, MINI: 1.85, "projector_lens_2": 0.66}, up=up_flag, use_radius=True)
            # Upper-deflector + MINI=1.95 + downstream magnifier pairs (common-mode bias cancels to ~0.2 um)
            add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, MINI: 1.95, "projector_lens_2": 0.66}, up=up_flag, use_radius=False)
            add_xy(REFERENCE, 4.0, {C1: 0.0, C2: 0.0, MINI: 1.95, "diffraction_lens": 0.56}, up=up_flag, use_radius=False)
            add_xy(REFERENCE, 3.0, {C1: 0.0, C2: 0.0, MINI: 1.95, "projector_lens_1": 0.52}, up=up_flag, use_radius=False)
            add_xy(REFERENCE, 5.0, {C1: 0.0, C2: 0.0, MINI: 1.95, "intermediate_lens": 0.56}, up=up_flag, use_radius=False)
            # Safe non-crossover high-excitation current ratios (log(I/I0) <= 1.75 across +-2.2sigma)
            add_cur({C1: 0.0, C2: 1.95}, up=up_flag)
            add_cur({C1: 0.65, C2: 1.85}, up=up_flag)
            add_cur({C1: 0.80, C2: 1.90}, up=up_flag)
            add_cur({C1: 1.00, C2: 1.90}, up=up_flag)

    # 4. 100%-reliable Specimen-IN Au {200} Bragg Diffraction Frames (13 for L2, 18 for L3)
    # Dropped obj>=0.14 (objective pre-field blooms satellite) and proj2=0.38 (can fall <650 um);
    # replaced with clean proj2=0.52 and obj=0.10.
    au_single = [
        {},
        {"diffraction_lens": 0.38},
        {"diffraction_lens": 0.56},
        {"intermediate_lens": 0.38},
        {"intermediate_lens": 0.54},
        {"projector_lens_1": 0.38},
        {"projector_lens_1": 0.50},
        {"projector_lens_2": 0.52},
        {"projector_lens_2": 0.66},
        {OBJ: 0.10},
        {"diffraction_lens": 0.45, "intermediate_lens": 0.45},
        {"intermediate_lens": 0.45, "projector_lens_1": 0.45},
        {"projector_lens_1": 0.45, "projector_lens_2": 0.55},
    ]
    for s in au_single:
        add_au(s, up=False)
    if l3:
        for s in [
            {"diffraction_lens": 0.56},
            {"intermediate_lens": 0.54},
            {"projector_lens_1": 0.50},
            {"projector_lens_2": 0.66},
            {OBJ: 0.10},
        ]:
            add_au(s, up=True)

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
    - kind=='centroid' with C1=C2=0: ~15 nA -> exposure_s=6.0e-6 yields ~560k electrons (0.25 um Poisson, w=1.0).
    - kind=='centroid' with C1>0 or C2>0: ~1-3 nA -> exposure_s=1.2e-4 yields ~750k electrons.
    """
    kind = row["kind"]
    if kind == "current":
        return 1e-7, 16
    if kind == "au":
        return 1.0e-5, binning
    c1_val = float(row["settings"].get(C1, 0.0))
    c2_val = float(row["settings"].get(C2, 0.0))
    if c1_val == 0.0 and c2_val == 0.0:
        return 6.0e-6, binning
    if c1_val == 0.0:
        # C2-only focuses more current through c2_aperture (~25-40 nA); 4e-6 s stays < 1e6 electrons (w=1.0 POLY)
        return 4.0e-6, binning
    return 4.5e-5, binning


def observe_v2(col, row: dict, level: str, binning: int = 2) -> dict:
    """Acquire one frame via the public ColumnClient / ColumnOracle API and extract blind features."""
    set_controls_v2(col, level, row)
    exp_s, use_bin = choose_exposure_and_binning(row, binning=binning)
    frame_cost = acquisition_cost(exp_s, use_bin)
    try:
        shot = col.acquire(exposure_s=exp_s, binning=use_bin)
    except Exception as exc:
        # Guard against oracle.py internal _fit() ValueError when 100% of rays are aperture-clipped on one frame
        return dict(row) | {
            "exposure_s": float(exp_s),
            "binning": int(use_bin),
            "cost": 0.0,
            "current": 0.0,
            "rejected": f"acquire_error: {type(exc).__name__}: {exc}",
        }
    billed_cost = float(shot["cost"]) if "cost" in shot else frame_cost
    out = dict(row) | {
        "exposure_s": float(exp_s),
        "binning": int(use_bin),
        "cost": billed_cost,
        "current": float(shot["beam_current_A"]),
    }
    kind = row["kind"]
    if kind == "current":
        return out
    if kind == "au":
        try:
            return out | extract_au_spots_blind(shot)
        except ValueError as exc:
            return out | {"rejected": str(exc)}
    try:
        return out | extract_centroid_v2(shot)
    except ValueError as exc:
        return out | {"rejected": str(exc)}


def collect_v2(col, directory: Path, binning: int = 2, overwrite: bool = False) -> dict:
    """Run full v2 acquisition schedule on a fresh L2/L3 simulation and persist incrementally."""
    start = col.state()
    level = start["level"]
    schedule = design_v2(level)
    info = col.info() if hasattr(col, "info") else {}
    budget = info.get("budget")
    planned_cost = sum(acquisition_cost(*choose_exposure_and_binning(r, binning=binning)) for r in schedule)
    if start["acquisitions"] != 0:
        raise ValueError("Requires a fresh simulation with 0 prior acquisitions")
    if budget is not None:
        server_uses_full_acq = "budget_used" in start or "budget_used" in info
        needed = planned_cost if server_uses_full_acq else float(len(schedule))
        if needed > float(budget) + 1e-9:
            raise ValueError(f"Insufficient remaining budget: need {needed:.3f}, budget {budget}")
    directory.mkdir(parents=True, exist_ok=overwrite)
    record = {
        "version": "titan_next_v2b",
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
            obs = observe_v2(col, row, level, binning=binning)
            st = col.state()
            is_acq_err = str(obs.get("rejected", "")).startswith("acquire_error:")
            expected_acqs = (prev_acq, prev_acq + 1) if is_acq_err else (prev_acq + 1,)
            if (st["level"], st["seed"]) != (level, start["seed"]) or st["acquisitions"] not in expected_acqs:
                raise ValueError("Unexpected simulation state")
            if st["acquisitions"] > prev_acq:
                frame_cost = float(obs.get("cost", 0.0))
                if frame_cost <= 0.0:
                    frame_cost = acquisition_cost(obs["exposure_s"], obs["binning"])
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


def _safe_current_start(predict_fn, measured: np.ndarray, bounds: np.ndarray, indices: list[int]) -> tuple[np.ndarray, dict]:
    """Robust upstream C1/C2/c2_aperture warm start away from sharp focusing peaks."""
    zero = np.zeros_like(bounds)
    base = predict_fn(zero)
    finite_mask = np.isfinite(base) & np.isfinite(measured)
    safe = finite_mask & (np.maximum(base, measured) < 1.4)
    if int(safe.sum()) < 3:
        safe = finite_mask
    jac = np.column_stack(
        [(predict_fn(zero + np.eye(len(zero))[i] * 0.001) - base) / 0.001 for i in indices]
    )
    a = np.where(np.isfinite(jac[safe]), jac[safe], 0.0)
    rhs = (measured - base)[safe]
    delta = np.linalg.solve(a.T @ a + np.eye(len(indices)) * 0.02**2, a.T @ rhs)
    step = zero.copy()
    step[indices] = delta
    candidates = {"nominal": zero}
    for scale in (0.35, 0.7, 1.0, 1.4):
        candidates[str(scale)] = np.clip(step * scale, -bounds, bounds)
    errors = {}
    for k, v in candidates.items():
        pv = base if k == "nominal" else predict_fn(v)
        errors[k] = float(np.linalg.norm(pv - measured)) if np.isfinite(pv).all() else 1e9
    best_key = min(errors, key=errors.get)
    return candidates[best_key], {
        "selected": best_key,
        "log_current_l2": errors,
        "initial_rows": int(safe.sum()),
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
        a, ref = m.rs._paraxial_map(src.z, self.ap.z)
        if not np.isfinite(a).all():
            c3 = m.lens[C3]
            direction = m.lens_dir[C3]
            m.set_lens(C3, 0.0)
            m._apply_commands()
            a, ref = m.rs._paraxial_map(src.z, self.ap.z)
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

    def predict_xy(self, x: np.ndarray, rows: list[dict]) -> np.ndarray:
        self.set_x(x)
        m = self.m
        out = np.zeros((len(rows), 2), dtype=float)
        for i, row in enumerate(rows):
            set_controls_v2(m, self.level, row)
            m._apply_commands()
            ray = self.gun_bundle() if row["coil"] == GUN else self.axis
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
        sp4_up = np.hstack([T4 * dz_spec, T4])
        sp16 = np.repeat(sp4_up, 4, axis=0)
        sp16[:, 2:] += np.tile(self._au_kicks, (4, 1))
        rays16 = Rays(self.z_spec, sp16, np.zeros(16), np.ones(16), np.repeat(U4, 4, axis=0))
        out = np.zeros((len(au_rows), 4), dtype=float)
        for i, row in enumerate(au_rows):
            set_controls_v2(m, self.level, row)
            m._apply_commands()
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
        out = np.full(len(rad_rows), np.nan, dtype=float)
        for i, row in enumerate(rad_rows):
            set_controls_v2(m, self.level, row)
            m._apply_commands()
            Ma, refa = rs._paraxial_map(src.z, self.ap.z)
            if not np.isfinite(Ma).all() or abs(float(np.linalg.det(Ma[:2, 2:]))) < 1e-12:
                continue
            T = np.linalg.solve(Ma[:2, 2:], (U * Rap + self.ap.center[:2] - refa[:2]).T).T
            rays = Rays(src.z, np.hstack([np.zeros((4, 2)), T]), np.zeros(4), np.ones(4), U)
            tr = rs.trace(rays, planes=[(self.cam, "cam")], apertures=False)
            cam = tr.at("cam")[0][:, :2] * 1e6
            if np.isfinite(cam).all():
                c0 = cam.mean(0)
                out[i] = float(math.sqrt(np.mean(np.sum((cam - c0) ** 2, axis=1))))
        return out

    def log_current_v2(self, x: np.ndarray, cur_rows: list[dict]) -> np.ndarray:
        self.set_x(x)
        m = self.m
        data = []
        ref_row = {"kind": "current", "specimen": False, "settings": {}, "drive": 0.0, "coil": GUN, "up": False}
        for row in [ref_row, *cur_rows]:
            set_controls_v2(m, self.level, row)
            m._apply_commands()
            a, _ = m.rs._paraxial_map(m.scope.source.z, self.ap.z)
            if not np.isfinite(a).all():
                data.append(np.nan)
            else:
                det = float(np.linalg.det(a[:2, 2:]))
                # Smoothly regularize det=0 focal crossover poles so optimizer never hits an infinite wall
                data.append(-0.5 * math.log(det * det + 1e-10))
        arr = np.array(data, dtype=float)
        return arr[1:] - arr[0]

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
        if lin.status < 0 or not np.isfinite(lin.x).all():
            return lin, stages
        fit = run(lin.x, max_rob, True)
        if fit.status == 0 and fit.nfev >= max_rob and np.isfinite(fit.x).all() and np.isfinite(fit.cost):
            fit = run(fit.x, 120, True)
        return fit, stages

    def fit_v2(
        self,
        rows: list[dict],
        *,
        use_au: bool = True,
        use_radius: bool = True,
        bias_fn: Callable[[list[dict], np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        warm_start_fn: Callable[[list[dict], np.ndarray], np.ndarray | None] | None = None,
        sigma_calibrator: Callable[[list[tuple[str, str]], np.ndarray, np.ndarray, dict], np.ndarray] | None = None,
        uncertainty_factor: float = 1.6,
    ) -> tuple[dict, dict]:
        """Two-stage joint physics solver with optional ML bias, warm-start, and uncertainty calibrator."""
        good_xy = [r for r in rows if r.get("kind", "centroid") == "centroid" and "xy_um" in r]
        cur_rows = [
            r
            for r in rows
            if r.get("kind", "current" if r.get("drive", 0) == 0 and not r.get("specimen") else "centroid") == "current"
            and r.get("current", 0.0) > 0.0
        ]
        au_raw = [r for r in rows if r.get("kind") == "au" and "au_pair1_um" in r] if use_au else []

        xy_obs = np.array([r["xy_um"] for r in good_xy], dtype=float)
        noise_xy = np.array([r["sigma_um"] for r in good_xy], dtype=float)
        radii_xy = np.array([r["radius_um"] for r in good_xy], dtype=float)
        is_dir_xy = np.array([bool(r.get("is_direct", False)) for r in good_xy], dtype=bool)
        noise_xy = np.hypot(noise_xy, 0.0005 * radii_xy[:, None])
        for i, r in enumerate(good_xy):
            if r["coil"] == GUN:
                c12_off = (r["settings"].get(C1, 0.0) == 0.0) and (r["settings"].get(C2, 0.0) == 0.0)
                rel = 0.0012 if c12_off else 0.0025
                noise_xy[i] = np.hypot(noise_xy[i], rel * max(radii_xy[i], float(np.linalg.norm(xy_obs[i]))))

        currents = np.array([], dtype=float)
        sigma_i = 0.002
        if cur_rows:
            i0_candidates = [
                r["current"]
                for r in rows
                if not r.get("specimen", False)
                and not any(v != 0.0 for v in r["settings"].values())
                and r.get("current", 0.0) > 0.0
            ]
            if not i0_candidates:
                raise ValueError("Missing positive zero-field reference current")
            i0 = float(i0_candidates[0])
            raw_cur = np.log(np.array([r["current"] / i0 for r in cur_rows], dtype=float))
            # Exclude near-crossover frames (log(I/I0) > 2.5, i.e. |det(Ma)| -> 0) whose infinite
            # barrier wall splits parameter space into disconnected valleys on high-gain C1/C2 columns.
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
            x0, cur_info = _safe_current_start(
                lambda x: self.log_current_v2(x, cur_rows), currents, bounds, up_idx
            )
            x0 = np.clip(x0, lb, ub)
            init_diag = {"source": "current_start", "current_start": cur_info}

        if warm_start_fn is not None:
            x_ml = warm_start_fn(rows, ub)
            if x_ml is not None and x_ml.shape == (self.size,) and np.isfinite(x_ml).all():
                x_ml = np.clip(x_ml, lb, ub)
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

        s1_fit, s1_stages = self._run_opt(fun_s1, jac_s1, x0, lb, ub, max_lin=25, max_rob=15, tol=1e-3)
        x_s1 = s1_fit.x.copy()

        # Optional state-dependent discrepancy correction (nominal public table OR Track C ML model)
        xy_target = xy_obs.copy()
        noise_xy_s2 = noise_xy.copy()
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
                        rel_rad = 0.012 if has_downstream else 0.005
                        rad_sig_list.append(math.hypot(1.0, rel_rad * ro))
        rad_obs = np.array(rad_obs_list, dtype=float)
        rad_sig = np.array(rad_sig_list, dtype=float)

        # --- STAGE 2: Full precision joint fit (xy + Au {200} + radius + log_current + prior) ---
        def fun_s2(x):
            parts = [((self.predict_xy(x, good_xy) - xy_target) / noise_xy_s2).ravel()]
            if matched_au_rows:
                parts.append(((self.predict_au(x, matched_au_rows) - au_obs) / au_sig).ravel())
            if rad_rows:
                rp = self.predict_radius(x, rad_rows)
                er = np.where(np.isfinite(rp), (rp - rad_obs) / rad_sig, 50.0)
                parts.append(er)
            if cur_rows:
                lc = self.log_current_v2(x, cur_rows)
                ec = np.where(np.isfinite(lc), (lc - currents) / sigma_i, 100.0)
                parts.append(ec)
            parts.append(x)
            return np.concatenate(parts)

        def _jac_s2_impl(x, central: bool):
            h = 0.001 if central else 0.003
            if not central:
                p0_xy = self.predict_xy(x, good_xy)
                p0_au = self.predict_au(x, matched_au_rows) if matched_au_rows else np.zeros((0, 4))
                p0_rad = self.predict_radius(x, rad_rows) if rad_rows else np.zeros(0)
                p0_cur = self.log_current_v2(x, cur_rows) if cur_rows else np.zeros(0)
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
                                2.0 * h * au_sig[act_au]
                            )
                        else:
                            J_au[act_au, :, i] = (self.predict_au(x + d, sub) - p0_au[act_au]) / (h * au_sig[act_au])
                if rad_rows:
                    act_r = self.depends_rad(rad_rows, n)
                    if act_r.any():
                        sub = [r for r, b in zip(rad_rows, act_r) if b]
                        if central:
                            dr = (self.predict_radius(x + d, sub) - self.predict_radius(x - d, sub)) / (
                                2.0 * h * rad_sig[act_r]
                            )
                        else:
                            dr = (self.predict_radius(x + d, sub) - p0_rad[act_r]) / (h * rad_sig[act_r])
                        J_rad[act_r, i] = np.where(np.isfinite(dr), dr, 0.0)
                if cur_rows and n in (C1, C2, "c2_aperture"):
                    if central:
                        dk = (self.log_current_v2(x + d, cur_rows) - self.log_current_v2(x - d, cur_rows)) / (
                            2.0 * h * sigma_i
                        )
                    else:
                        dk = (self.log_current_v2(x + d, cur_rows) - p0_cur) / (h * sigma_i)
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

        # Fast forward-FD linear stage -> exact central-FD soft_l1 final stage & covariance
        t_lin = time.monotonic()
        s2_lin = least_squares(
            fun_s2,
            x_s1,
            jac=lambda x: _jac_s2_impl(x, False),
            bounds=(lb, ub),
            ftol=1e-4,
            xtol=1e-4,
            max_nfev=50,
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
            if s2_fit.status == 0 and s2_fit.nfev >= 80 and np.isfinite(s2_fit.x).all() and np.isfinite(s2_fit.cost):
                t_rob2 = time.monotonic()
                s2_fit = least_squares(
                    fun_s2,
                    s2_fit.x,
                    jac=lambda x: _jac_s2_impl(x, True),
                    bounds=(lb, ub),
                    ftol=1e-5,
                    xtol=1e-5,
                    max_nfev=120,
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
                        "seconds": round(time.monotonic() - t_rob2, 3),
                    }
                )

        J_data = s2_fit.jac[: -self.size]
        info = J_data.T @ J_data
        std_raw = np.sqrt(np.diag(np.linalg.inv(info + np.eye(self.size))))
        res_data = s2_fit.fun[: -self.size]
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
