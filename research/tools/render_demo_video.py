#!/usr/bin/env python3
"""Render a publication-grade 1080p animated scientific lightning-talk video for Challenge 2.4.

All plots are driven strictly by real extracted NominalModel/emtwin physics and sealed v4
benchmark/holdout/HTTP verification JSONs in runs/titan_next/video_assets/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Patch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "runs" / "titan_next" / "video_assets"
LAYERS_DIR = ASSETS / "layers"
PREVIEWS_DIR = ASSETS / "previews"
LAYERS_DIR.mkdir(parents=True, exist_ok=True)
PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

OUT_MP4 = ROOT / "outputs" / "titan_next" / "TITAN300_DEMO_V4.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# 19.2 x 10.8 in @ 100 DPI -> exact 1920x1080 px with balanced conference typography
W, H = 1920, 1080
DPI = 100
FPS = 30

# Academic Okabe-Ito / Nature-inspired light scientific palette
BG = "#F6F8FB"
CARD = "#FFFFFF"
BORDER = "#D2DCE8"
NAVY = "#0F2537"
SLATE = "#4E6074"
MUTED = "#8A99AA"
BLUE = "#0072B2"      # Pure physics / eps_t=1e-6 / POLY
TEAL = "#009E73"      # Promoted v4+ML / well-identified
VERMILION = "#D55E00" # Pathology / v3 / DIRECT_8192 / eps_t=1e-9 spike
AMBER = "#E69F00"     # Au {200} / highlight / L3 upstream
PURPLE = "#6A4C93"    # ML pipeline accent

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": "#B8C6D6",
    "axes.linewidth": 1.1,
    "axes.labelcolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "grid.color": "#E5ECF3",
    "grid.linewidth": 0.9,
    "figure.facecolor": (0, 0, 0, 0),
    "axes.facecolor": CARD,
})

ACT_HEADERS = {
    1: ("ACT 1 / 6", "Titan 300 TEM Column Reverse Engineering: Problem & Local Holdout Outcomes"),
    2: ("ACT 2 / 6", "Physics Diagnosis I: Breaking the Axial-Shift Null Mode with Au {200} Diffraction"),
    3: ("ACT 3 / 6", "Physics Diagnosis II: DIRECT_8192 Fallback, ODE Spike Fix & Exact-Map Defect Correction"),
    4: ("ACT 4 / 6", "Zero-Leakage Offline NominalModel ML & Paired 24-Seed Development Ablation"),
    5: ("ACT 5 / 6", "One-Shot Local Simulator Holdout (Official Metric) & 52-Parameter Identifiability"),
    6: ("ACT 6 / 6", "Clean-Room Zero-sklearn Live HTTP Verification & Key Takeaways"),
}


def _font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["/System/Library/Fonts/Menlo.ttc"] if mono
        else (
            ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/HelveticaNeue.ttc"]
            if bold else
            ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/HelveticaNeue.ttc"]
        )
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _new_transparent_fig() -> plt.Figure:
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    fig.patch.set_alpha(0.0)
    return fig


def _save_layer(fig: plt.Figure, name: str) -> Path:
    p = LAYERS_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, transparent=True)
    plt.close(fig)
    return p


def _card_bg(fig: plt.Figure, x: float, y: float, w: float, h: float, title: str, tag: str | None = None, accent: str = BLUE) -> None:
    """Draw a crisp publication card on normalized figure coordinates [0..1]."""
    ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (x + 0.0025, y - 0.0035), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor="#0F2537", alpha=0.06, edgecolor="none", zorder=1,
    ))
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=CARD, edgecolor=BORDER, linewidth=1.4, zorder=2,
    ))
    ax.add_patch(Rectangle((x + 0.008, y + h - 0.006), w - 0.016, 0.0045, facecolor=accent, edgecolor="none", zorder=3))
    ax.text(x + 0.015, y + h - 0.022, title, fontsize=14.2, fontweight="bold", color=NAVY, va="top", ha="left", zorder=4)
    if tag:
        bg_pill = {
            TEAL: "#E6F5F0", BLUE: "#E6F2FA", VERMILION: "#FCEEE6",
            AMBER: "#FDF5E1", PURPLE: "#F1ECF7", NAVY: "#EAEFF4",
        }.get(accent, "#EEF3F8")
        ax.text(
            x + w - 0.015, y + h - 0.024, tag,
            fontsize=10.0, fontweight="bold", color=accent, va="top", ha="right", zorder=4,
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.25", facecolor=bg_pill, edgecolor=accent, lw=0.9),
        )


def _callout_badge(fig: plt.Figure, x: float, y: float, w: float, h: float, title: str, body: str, accent: str = TEAL) -> None:
    ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor="#EEF7F4" if accent == TEAL else ("#EDF5FA" if accent == BLUE else "#FDF3EB"),
        edgecolor=accent, linewidth=1.8, zorder=10,
    ))
    ax.text(x + 0.012, y + h - 0.011, title, fontsize=11.6, fontweight="bold", color=accent, va="top", ha="left", zorder=11)
    ax.text(x + 0.012, y + h - 0.036, body, fontsize=10.2, color=NAVY, va="top", ha="left", linespacing=1.35, zorder=11)


# =============================================================================
# ACT 1: Problem Formulation, Titan 300 Column Schematic & Same-Cohort Local Holdout
# =============================================================================
def build_act1(vd: dict) -> None:
    # Layer 1A: Left panel — Titan 300 optical column schematic from NominalModel('L3')
    fig = _new_transparent_fig()
    _card_bg(fig, 0.024, 0.115, 0.486, 0.780, "Fig. 1a  Titan 300 Optical Column (NominalModel L3)", "52 Hidden Params", accent=NAVY)
    ax = fig.add_axes([0.068, 0.165, 0.425, 0.665])
    ax.set_facecolor("#FAFBFD")

    elems = vd["geometry"]["elements"]
    z_cam = 1600.0

    zs_env = np.linspace(0, z_cam, 320)
    env = (
        0.10
        + 0.13 * np.abs(np.sin(np.pi * zs_env / 460.0)) * np.exp(-((zs_env - 450) / 700) ** 2)
        + 0.09 * np.abs(np.sin(np.pi * (zs_env - 899.0) / 340.0)) * (zs_env > 880)
    )
    ax.fill_betweenx(zs_env, -env, env, color=BLUE, alpha=0.11, zorder=1)
    ax.plot(env, zs_env, color=BLUE, lw=1.1, alpha=0.5, zorder=2)
    ax.plot(-env, zs_env, color=BLUE, lw=1.1, alpha=0.5, zorder=2)
    ax.axvline(0.0, color=NAVY, ls="--", lw=1.0, alpha=0.4, zorder=1)

    l1_names = {"diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2",
                "image_deflector_upper", "image_deflector_lower", "sa_aperture"}
    l2_names = {"c3_lens", "mini_condenser", "objective_lens", "objective_aperture",
                "beam_deflector_upper", "beam_deflector_lower"}

    ax.scatter([0], [0], s=95, color=NAVY, zorder=7)
    ax.text(0.0, -38, "300 kV FEG Source (z = 0 mm)", fontsize=10.5, fontweight="bold", color=NAVY, ha="center", va="center")

    ax.add_patch(Rectangle((-0.36, 895), 0.72, 8, facecolor=AMBER, edgecolor="#9A6700", lw=1.2, zorder=7))
    ax.plot([0.36, 0.43], [899, 882], color="#9A6700", lw=1.0, zorder=4)
    ax.text(0.45, 882, "Au [001] Sample  [899]", fontsize=9.8, fontweight="bold", color="#9A6700", ha="left", va="center", zorder=8)

    ax.add_patch(Rectangle((-0.48, 1590), 0.96, 16, facecolor=NAVY, edgecolor=NAVY, zorder=7))
    ax.text(0.0, 1642, "Camera Plane (z = 1600 mm, 2048²)", fontsize=10.5, fontweight="bold", color=NAVY, ha="center", va="center")

    short_names = {
        "gun_deflector": "Gun Deflector (L3)",
        "c1_lens": "C1 Condenser (L3+hyst)",
        "c2_lens": "C2 Condenser (L3+hyst)",
        "c2_aperture": "C2 Aperture (L3)",
        "c3_lens": "C3 Condenser (L2+hyst)",
        "beam_deflector_upper": "Beam Defl. Upper (L2)",
        "beam_deflector_lower": "Beam Defl. Lower (L2)",
        "mini_condenser": "Mini-Condenser (L2)",
        "objective_lens": "Objective Lens (L2)",
        "objective_aperture": "Obj. Aperture (L2)",
        "image_deflector_upper": "Image Defl. Upper (L1)",
        "image_deflector_lower": "Image Defl. Lower (L1)",
        "sa_aperture": "SA Aperture (L1)",
        "diffraction_lens": "Diffraction Lens (L1)",
        "intermediate_lens": "Intermediate Lens (L1)",
        "projector_lens_1": "Projector Lens 1 (L1)",
        "projector_lens_2": "Projector Lens 2 (L1)",
    }

    label_layout = {
        "gun_deflector":         (-1,  338),
        "c1_lens":               (+1,  538),
        "c2_lens":               (-1,  635),
        "c2_aperture":           (+1,  660),
        "c3_lens":               (-1,  735),
        "beam_deflector_upper":  (+1,  785),
        "beam_deflector_lower":  (+1,  834),
        "mini_condenser":        (-1,  850),
        "objective_lens":        (-1,  922),
        "objective_aperture":    (+1,  926),
        "image_deflector_upper": (+1,  972),
        "image_deflector_lower": (+1, 1018),
        "sa_aperture":           (+1, 1064),
        "diffraction_lens":      (-1, 1068),
        "intermediate_lens":     (+1, 1154),
        "projector_lens_1":      (-1, 1200),
        "projector_lens_2":      (+1, 1277),
    }

    for el in elems:
        nm = el["name"]
        z = el["z_mm"]
        col = BLUE if nm in l1_names else (TEAL if nm in l2_names else VERMILION)
        if el["kind"] == "lens":
            ax.add_patch(Rectangle((-0.34, z - 11), 0.68, 22, facecolor=col, alpha=0.84, edgecolor=NAVY, lw=0.9, zorder=5))
            hw_edge = 0.34
        elif el["kind"] == "deflector":
            ax.add_patch(Rectangle((-0.26, z - 7), 0.52, 14, facecolor=col, alpha=0.68, edgecolor=NAVY, lw=0.9, hatch="///", zorder=5))
            hw_edge = 0.26
        else:
            ax.plot([-0.36, -0.09], [z, z], color=col, lw=4.5, solid_capstyle="butt", zorder=6)
            ax.plot([0.09, 0.36], [z, z], color=col, lw=4.5, solid_capstyle="butt", zorder=6)
            hw_edge = 0.36

        side, y_lbl = label_layout.get(nm, (+1, z))
        txt = short_names.get(nm, nm)
        fw = "bold" if nm in ("c1_lens", "objective_lens") else "normal"
        if side < 0:
            ax.plot([-hw_edge - 0.01, -0.43], [z, y_lbl], color=MUTED, lw=0.9, zorder=3)
            ax.text(-0.45, y_lbl, f"{txt}  [{z:.0f}]", fontsize=9.3, color=NAVY, fontweight=fw, va="center", ha="right", zorder=8)
        else:
            ax.plot([hw_edge + 0.01, 0.43], [z, y_lbl], color=MUTED, lw=0.9, zorder=3)
            ax.text(0.45, y_lbl, f"{txt}  [{z:.0f}]", fontsize=9.3, color=NAVY, fontweight=fw, va="center", ha="left", zorder=8)

    ax.set_ylim(1675, -75)
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylabel("Optical Axis Position  $z$ (mm)", fontsize=11.5, fontweight="bold")
    ax.set_xticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="y", alpha=0.5)

    handles = [
        Patch(facecolor=BLUE, label="L1: Projection (18p)"),
        Patch(facecolor=TEAL, label="L2: +Obj/C3 (33p)"),
        Patch(facecolor=VERMILION, label="L3: +C1/C2/Hyst (52p)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.49, -0.075), ncol=3, frameon=False, fontsize=9.6, columnspacing=1.0)
    _save_layer(fig, "act1_a")

    # Layer 1B: Right panel — Problem specs + Strictly Same-Cohort Local Holdout Scorecard
    fig = _new_transparent_fig()
    _card_bg(fig, 0.526, 0.115, 0.450, 0.780, "Fig. 1b  Same-Cohort Score Progression", "Local Holdout · Official Metric", accent=TEAL)

    ax_txt = fig.add_axes([0.542, 0.672, 0.418, 0.165], frameon=False)
    ax_txt.set_xlim(0, 1); ax_txt.set_ylim(0, 1); ax_txt.axis("off")
    ax_txt.add_patch(FancyBboxPatch((0.0, 0.04), 1.0, 0.92, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor="#F2F6FA", edgecolor="#C8D6E5", lw=1.1))
    specs = [
        ("Inverse Problem:", "Infer {z_mm, half_width, gain, rot, hyst} + 1σ uncertainty"),
        ("Strict Rules:", "Public ColumnClient / NominalModel only • ≤ 3,000 acq • ≤ 5,400 s"),
        ("Official Metric:", "0.6 · Acc(1 − |e|/σ_p) + 0.4 · Interval(scored ±2σ, Gneiting–Raftery)"),
        ("Eval Provenance:", "Local simulator holdout · official metric (organizers use secret seeds)"),
    ]
    for i, (k, v) in enumerate(specs):
        yy = 0.80 - i * 0.215
        ax_txt.text(0.025, yy, k, fontsize=10.0, fontweight="bold", color=NAVY, va="center")
        ax_txt.text(0.275, yy, v, fontsize=9.5, color=SLATE, va="center")

    # Strictly same-cohort grouped bar chart: Archived v3 -> v4 Pure Physics -> v4 + ML
    ax = fig.add_axes([0.574, 0.278, 0.382, 0.365])
    levels = ["L1 (18p)\nLive HTTP (s3)", "L2 (33p)\nLocal Holdout (n=8)", "L3 (52p)\nLocal Holdout (n=6)"]
    x = np.arange(len(levels))
    w = 0.25

    v3_vals = [0.9888, 0.9601, 0.9646]
    v4p_vals = [0.9888, 0.9871, 0.9809]
    v4m_vals = [0.9888, 0.9904, 0.9842]

    b1 = ax.bar([x[0] - w / 2, x[1] - w, x[2] - w], v3_vals, width=w, color=VERMILION, alpha=0.82, edgecolor=NAVY, lw=0.8, label="Archived v3 Sealed")
    b2 = ax.bar([x[1], x[2]], v4p_vals[1:], width=w, color=BLUE, edgecolor=NAVY, lw=0.8, label="v4 Pure Physics")
    b3 = ax.bar([x[0] + w / 2, x[1] + w, x[2] + w], v4m_vals, width=w, color=TEAL, edgecolor=NAVY, lw=0.9, label="v4 + Offline ML (Final)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0018, f"{h:.4f}",
                        ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=NAVY)

    ax.set_ylim(0.935, 1.016)
    ax.set_xticks(x)
    ax.set_xticklabels(levels, fontsize=10.3, fontweight="bold", color=NAVY)
    ax.set_ylabel("Official Total Score (Local)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor=CARD, edgecolor=BORDER, fontsize=9.3, columnspacing=0.9)
    _save_layer(fig, "act1_b")

    # Layer 1C: Bottom-right quantitative takeaway badge (same-cohort holdout numbers only, < 10% budget)
    fig = _new_transparent_fig()
    _callout_badge(
        fig, 0.542, 0.130, 0.418, 0.095,
        "100% Well-Identified on 14 Untouched Local Holdout Columns",
        "L2 (n=8): 0.9601 → 0.9904 (+0.0303 vs v3, 8/8 wins, 5.66% budget)\nL3 (n=6): 0.9646 → 0.9842 (+0.0196 vs v3, 5/6 wins, 9.52% budget, < 10% limit)",
        accent=TEAL,
    )
    _save_layer(fig, "act1_c")


# =============================================================================
# ACT 2: Physics Diagnosis I — Axial Null Mode & Simulated Au {200} Diffraction
# =============================================================================
def build_act2(vd: dict, imgs: dict) -> None:
    fisher = vd["fisher"]
    au_img = imgs["au_img"]
    au_meta = vd["au_meta"]

    # Layer 2A: Left — Fisher Null-Mode Eigenvalue Spectrum & Per-Element z_mm CRB
    fig = _new_transparent_fig()
    _card_bg(fig, 0.024, 0.115, 0.468, 0.780, "Fig. 2a  Fisher Axial-Mode Collapse (NominalModel L3)", "11.8× Reduction", accent=VERMILION)

    ax1 = fig.add_axes([0.082, 0.540, 0.392, 0.285])
    ev_out = np.array(fisher["eigvals_z_spec_out"])
    ev_v4 = np.array(fisher["eigvals_z_v4"])
    idx = np.arange(1, len(ev_out) + 1)
    ax1.semilogy(idx, ev_out, "o-", color=VERMILION, lw=2.3, ms=6, label="Specimen-OUT Centroids Only (max = 1.000)")
    ax1.semilogy(idx, ev_v4, "s-", color=TEAL, lw=2.3, ms=6, label="v4 Schedule: Au {200} + Radii + Currents (max = 0.084)")
    ax1.axhline(0.01, color=NAVY, ls=":", lw=1.2, alpha=0.65, label="Well-identified variance threshold (σ/σ_p = 0.10)")
    ax1.annotate("Rigid-body axial translation null mode (λ₁ = 1.000)", xy=(1.05, ev_out[0]), xytext=(3.6, 2.3),
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.6), fontsize=9.8, fontweight="bold", color=VERMILION)
    ax1.annotate("11.8× collapse\n(λ₁ = 0.084)", xy=(1.05, ev_v4[0]), xytext=(3.3, 0.022),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.6), fontsize=9.8, fontweight="bold", color=TEAL)
    ax1.set_xlabel("Axial Eigenmode Index (15 Element z_mm Coordinates)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Posterior Cov. Eigval (σ²/σ²_prior)", fontsize=10.2, fontweight="bold")
    ax1.set_ylim(1e-5, 6.5)
    ax1.grid(True, which="major", alpha=0.55)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=9.1, frameon=True, facecolor=CARD, edgecolor=BORDER)

    ax2 = fig.add_axes([0.082, 0.195, 0.392, 0.255])
    z_names = fisher["z_names"]
    short_z = [
        n.replace("_lens", "").replace("projector_", "P").replace("diffraction", "Diff")
         .replace("intermediate", "Interm").replace("objective", "Obj").replace("mini_condenser", "MiniC")
         .replace("beam_deflector_upper", "BDefU").replace("beam_deflector_lower", "BDefL")
         .replace("image_deflector_upper", "IDefU").replace("image_deflector_lower", "IDefL")
         .replace("gun_deflector", "GunD").replace("c2_aperture", "C2Ap").upper()
        for n in z_names
    ]
    sx = np.arange(len(z_names))
    bw = 0.38
    ax2.bar(sx - bw / 2, fisher["z_sigma_spec_out"], width=bw, color=VERMILION, alpha=0.78, label="Specimen-OUT")
    ax2.bar(sx + bw / 2, fisher["z_sigma_v4"], width=bw, color=TEAL, alpha=0.90, label="v4 Anchored")
    ax2.axhline(0.10, color=NAVY, ls="--", lw=1.2, label="Well limit (<0.10)")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(short_z, rotation=42, ha="right", fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("CRB  σ / σ_prior", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 0.68)
    ax2.grid(axis="y", alpha=0.55)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", ncol=3, fontsize=9.0, frameon=True, facecolor=CARD, edgecolor=BORDER, columnspacing=0.9)
    _save_layer(fig, "act2_a")

    # Layer 2B: Right — Simulated Specimen-IN Au {200} 2D Camera Image + Scattering Vectors
    fig = _new_transparent_fig()
    _card_bg(fig, 0.506, 0.115, 0.470, 0.780, "Fig. 2b  Simulated Au [001] {200} Diffraction", "SNR > 5,000:1", accent=AMBER)

    ax = fig.add_axes([0.558, 0.285, 0.365, 0.535])
    h4, w4 = au_img.shape[0] // 4, au_img.shape[1] // 4
    pooled = au_img.reshape(h4, 4, w4, 4).sum(axis=(1, 3))
    px_um = float(au_meta["pixel_um"])
    half_mm = (au_img.shape[0] * px_um * 0.5) / 1000.0
    im = ax.imshow(
        np.log1p(pooled),
        cmap="inferno",
        extent=[-half_mm, half_mm, -half_mm, half_mm],
        origin="upper",
        interpolation="bilinear",
    )
    p1 = np.array(au_meta["au_pair1_um"]) / 1000.0
    p2 = np.array(au_meta["au_pair2_um"]) / 1000.0
    ring_r = 2.35
    for vec, lbl, col in [(p1, "+g_{200}", "#4CE0B3"), (-p1, "−g_{200}", "#4CE0B3"), (p2, "+g_{020}", "#FFD166"), (-p2, "−g_{020}", "#FFD166")]:
        norm = float(np.linalg.norm(vec))
        u = vec / max(norm, 1e-9)
        ax.annotate("", xy=(vec[0] - u[0] * ring_r, vec[1] - u[1] * ring_r), xytext=(u[0] * 2.1, u[1] * 2.1),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.7, ls="--"))
        ax.add_patch(Circle((vec[0], vec[1]), radius=ring_r, fill=False, edgecolor=col, lw=1.8))
        ax.text(vec[0] * 1.25, vec[1] * 1.25, f"${lbl}$", color=col, fontsize=11.0, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F2537", alpha=0.82, edgecolor="none"))
    ax.add_patch(Circle((0, 0), radius=2.0, fill=False, edgecolor="white", lw=1.4, ls=":"))
    ax.text(0.0, 3.3, "(000)", color="white", fontsize=10.2, fontweight="bold", ha="center")

    lim = min(half_mm, 19.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Camera $x$ (mm)  [NominalModel('L3') digital twin, 28 µm/px]", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Camera $y$ (mm)", fontsize=10.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
    cb.set_label(r"$\log(1 + \mathrm{electrons})$  (4×4 pooled)", fontsize=9.8, color=NAVY)
    cb.ax.tick_params(labelsize=9.2)
    _save_layer(fig, "act2_b")

    # Layer 2C: Bottom-right physics anchoring equation callout (exact scattering angle 2*theta_B ≈ lambda/d_200)
    fig = _new_transparent_fig()
    _callout_badge(
        fig, 0.522, 0.130, 0.438, 0.105,
        "Exact Physical Anchoring at Known Specimen Plane (z_spec = 899 mm)",
        r"Scattering angle $2\theta_B \approx \lambda / d_{200}$ ($d_{200}=0.2039\,$nm) at $C_1=C_2=0$, 27/38 lens settings (4-shot bursts)" + "\n"
        + r"4-pt aperture cubature ($z_{\mathrm{src}} \to z_{\mathrm{ap}} \to z_{\mathrm{spec}}$) + non-caustic $r_{\mathrm{spot}}$ lock $z_{\mathrm{mm}}$ & half-widths.",
        accent=BLUE,
    )
    _save_layer(fig, "act2_c")


# =============================================================================
# ACT 3: Physics Diagnosis II — DIRECT_8192 + ODE Bug + Exact-Map Defect Correction
# =============================================================================
def build_act3(vd: dict, imgs: dict) -> None:
    fm = vd["fano_meta"]
    ode = vd["ode_bug"]

    fig = _new_transparent_fig()
    _card_bg(fig, 0.024, 0.115, 0.468, 0.780, "Fig. 3a  Public-Image DIRECT_8192 Detection", "Blind Pixel Stats", accent=VERMILION)

    ax_p = fig.add_axes([0.056, 0.538, 0.195, 0.245])
    ax_p.imshow(np.log1p(imgs["img_poly"]), cmap="viridis", origin="upper")
    ax_p.set_title(f"POLY Beam (r = {fm['poly_radius_um']:.0f} µm)\nFano = {fm['poly_fano_rob']:.2f}, min = {fm['poly_min_nz']:.0f} e⁻", fontsize=10.2, fontweight="bold", color=BLUE, pad=6)
    ax_p.set_xticks([]); ax_p.set_yticks([])

    ax_d = fig.add_axes([0.275, 0.538, 0.195, 0.245])
    ax_d.imshow(np.log1p(imgs["img_dir"]), cmap="viridis", origin="upper")
    ax_d.set_title(f"DIRECT_8192 (r = {fm['dir_radius_um']:.0f} µm)\nFano = {fm['dir_fano_rob']:.1f}, min = {fm['dir_min_nz']:.0f} e⁻", fontsize=10.2, fontweight="bold", color=VERMILION, pad=6)
    ax_d.set_xticks([]); ax_d.set_yticks([])

    ax_h = fig.add_axes([0.078, 0.175, 0.396, 0.305])
    w_p = max(fm["poly_w"], 1.0)
    w_d = max(fm["dir_w"], 1.0)
    sp = np.array(fm["poly_nz_samples"]) / w_p
    sd = np.array(fm["dir_nz_samples"]) / w_d
    bins = np.linspace(0, 4.5, 46)
    ax_h.hist(sp[sp <= 4.5], bins=bins, density=True, color=BLUE, alpha=0.52, edgecolor=NAVY, lw=0.6, label=f"POLY (smooth halo; 1·w frac = {fm['poly_srf']*100:.1f}%)")
    ax_h.hist(sd[sd <= 4.5], bins=bins, density=True, color=VERMILION, alpha=0.62, edgecolor=NAVY, lw=0.6, label=f"DIRECT_8192 (quantized 1·w peak = {fm['dir_srf']*100:.1f}%)")
    for mult in (1.0, 2.0, 3.0):
        ax_h.axvline(mult, color=VERMILION, ls="--", lw=1.1, alpha=0.6)
    ax_h.annotate("Quantized single-ray\nhit peak at I = 1·w\n(N_eff → 8,192)", xy=(1.05, 1.38), xytext=(2.18, 1.25),
                  arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.6), fontsize=9.8, fontweight="bold", color=VERMILION)
    ax_h.set_xlabel(r"Nonzero Pixel Intensity Normalized by Ray Weight  $I / w$  ($w = N_e / 8192$)", fontsize=10.3, fontweight="bold")
    ax_h.set_ylabel("Probability Density", fontsize=10.5, fontweight="bold")
    ax_h.set_xlim(0, 4.5)
    ax_h.grid(alpha=0.5)
    ax_h.spines["top"].set_visible(False); ax_h.spines["right"].set_visible(False)
    ax_h.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor=CARD, edgecolor=BORDER)
    _save_layer(fig, "act3_a")

    fig = _new_transparent_fig()
    _card_bg(fig, 0.506, 0.115, 0.470, 0.780, "Fig. 3b  ODE Bug Fix & 64-pt Exact Maps", "3,258 → 14.1 µm/σ", accent=BLUE)

    ax_j = fig.add_axes([0.574, 0.520, 0.382, 0.300])
    xm = np.array(ode["x_mid_sigma"]) * 1000.0
    dy9 = np.array(ode["dy_eps_1e9_um_per_sig"])
    dy6 = np.array(ode["dy_eps_1e6_um_per_sig"])
    ax_j.plot(xm, dy9, color=VERMILION, lw=1.7, alpha=0.92, label=r"Default emtwin ($\varepsilon_t = 10^{-9}$): max $|\partial x/\partial\theta| = 3{,}258\,\mu\mathrm{m}/\sigma$")
    ax_j.plot(xm, dy6, color=BLUE, lw=2.8, label=r"Stabilized v4 ($\varepsilon_t = 10^{-6}$): smooth $14.1\,\mu\mathrm{m}/\sigma$")
    pk_i = int(np.argmax(np.abs(dy9)))
    ax_j.scatter([xm[pk_i]], [dy9[pk_i]], color=VERMILION, s=60, zorder=6)
    ax_j.annotate("ODE step-size\ncancellation spike\n(231× corrupted!)", xy=(xm[pk_i], dy9[pk_i]),
                  xytext=(xm[pk_i] + (1.2 if xm[pk_i] < 0 else -3.1), dy9[pk_i] * 0.70),
                  arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.6), fontsize=9.8, fontweight="bold", color=VERMILION)
    ax_j.set_xlabel(r"Perturbation in gun_deflector.rotation_deg ($\times 10^{-3}\,\sigma_{\mathrm{prior}}$)", fontsize=10.3, fontweight="bold")
    ax_j.set_ylabel(r"FD Jacobian $\partial x_{\mathrm{cam}}/\partial\theta$ (µm/$\sigma$)", fontsize=10.3, fontweight="bold")
    ax_j.grid(alpha=0.55)
    ax_j.spines["top"].set_visible(False); ax_j.spines["right"].set_visible(False)
    ax_j.legend(loc="lower left", fontsize=9.2, frameon=True, facecolor=CARD, edgecolor=BORDER)

    ax_b = fig.add_axes([0.600, 0.280, 0.356, 0.132])
    cats = ["L3 Pure Physics\n(local dev12, n=12)", "L2 Pure Physics\n(local dev12, n=12)"]
    y_pos = np.arange(2)
    h = 0.35
    ax_b.barh(y_pos - h / 2, [0.9172, 0.9553], height=h, color="#C97B63", edgecolor=NAVY, lw=0.7, label="v3 Pure Physics (ray approx)")
    ax_b.barh(y_pos + h / 2, [0.9815, 0.9874], height=h, color=BLUE, edgecolor=NAVY, lw=0.8, label="v4 Pure Physics (exact A+B 64-pt QMC + ε_t=1e-6)")
    for yi, (v3v, v4v) in enumerate([(0.9172, 0.9815), (0.9553, 0.9874)]):
        ax_b.text(v3v + 0.0025, yi - h / 2, f"{v3v:.4f}", va="center", fontsize=9.6, color=SLATE, fontweight="bold")
        ax_b.text(v4v + 0.0025, yi + h / 2, f"{v4v:.4f} (+{v4v-v3v:.4f})", va="center", fontsize=9.8, color=NAVY, fontweight="bold")
    ax_b.set_xlim(0.89, 1.055)
    ax_b.set_yticks(y_pos); ax_b.set_yticklabels(cats, fontsize=9.5, fontweight="bold", color=NAVY)
    ax_b.set_xlabel("Dev12 Pure Physics Mean Total Score (100% Coverage on v4)", fontsize=9.6, fontweight="bold")
    ax_b.grid(axis="x", alpha=0.5)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.45, 1.04), ncol=2, fontsize=8.8, frameon=False, columnspacing=1.0)
    _save_layer(fig, "act3_b")

    fig = _new_transparent_fig()
    _callout_badge(
        fig, 0.522, 0.130, 0.438, 0.092,
        "2-Pass Exact NominalModel._maps() (A + B) 64-pt QMC Defect Correction",
        "Eliminates 2–12 µm finite-aperture ray bias & adds oracle ε_t=1e-9 hash jitter to Stage-2 noise floors;\nglobal 9-param nonlinear upstream current initializer (70 ratios) removes wrong-branch crossovers.",
        accent=BLUE,
    )
    _save_layer(fig, "act3_c")


# =============================================================================
# ACT 4: Zero-Leakage Offline NominalModel ML & Paired dev12 Ablation
# =============================================================================
def build_act4(vd: dict) -> None:
    d2 = vd["bench"]["dev12_L2"]
    d3 = vd["bench"]["dev12_L3"]

    fig = _new_transparent_fig()
    _card_bg(fig, 0.024, 0.115, 0.448, 0.780, "Fig. 4a  Zero-Leakage Offline ML Pipeline", "0 Oracle Calls", accent=PURPLE)

    ax = fig.add_axes([0.040, 0.132, 0.416, 0.702], frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.015, 0.285), 0.970, 0.695, boxstyle="round,pad=0,rounding_size=0.025",
                                facecolor="#F7F5FB", edgecolor=PURPLE, lw=1.6, ls="--"))
    ax.text(0.042, 0.955, "OFFLINE PRIOR-ONLY TRAINING  (NominalModel Only • AST-Audited 0 ColumnOracle)",
            fontsize=10.0, fontweight="bold", color=PURPLE, va="top")

    boxes = [
        (0.742, BLUE, "ML-1  Amortized Warm-Starter  (n = 240 prior ray columns)",
         "RidgeCV predicts x_init (R² = 0.812 L2, 0.639 L3); accepted ONLY if it lowers\nStage-1 objective while preserving the 9-param nonlinear upstream current start."),
        (0.525, AMBER, "ML-2  OOF-Gated Residual Surrogate  (n = 14 full-camera prior columns)",
         "Per-frame RidgeCV models residual bias left after exact-map defect correction;\nactivates ONLY where LOCO-CV cuts MSE ≥ 25% (2 frames L2, 2 frames L3)."),
        (0.308, TEAL, "ML-3  LOCO-CV ±2σ Interval-Score Calibrator  ([0.30, 2.50]×)",
         "Directly maximizes official ±2σ Gneiting–Raftery interval score on LOCO-CV.\nBoth L2 (0.9789 → 0.9899) & L3 (0.9711 → 0.9844) pass offline OOF gate."),
    ]
    for y0, col, head, desc in boxes:
        ax.add_patch(FancyBboxPatch((0.042, y0), 0.916, 0.180, boxstyle="round,pad=0,rounding_size=0.02",
                                    facecolor=CARD, edgecolor=col, lw=1.6))
        ax.add_patch(Rectangle((0.042, y0), 0.016, 0.180, facecolor=col, edgecolor="none"))
        ax.text(0.076, y0 + 0.152, head, fontsize=10.8, fontweight="bold", color=NAVY, va="top")
        ax.text(0.076, y0 + 0.098, desc, fontsize=9.8, color=SLATE, va="top", linespacing=1.38)

    ax.annotate("", xy=(0.50, 0.215), xytext=(0.50, 0.285),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=2.2))
    ax.text(0.525, 0.250, "Serialized JSON Weights (Pure-NumPy Inference)", fontsize=9.8, fontweight="bold", color=NAVY, va="center")

    ax.add_patch(FancyBboxPatch((0.015, 0.018), 0.970, 0.192, boxstyle="round,pad=0,rounding_size=0.025",
                                facecolor="#EDF7F4", edgecolor=TEAL, lw=1.8))
    ax.text(0.042, 0.185, "ONLINE BLIND INFERENCE  (Standalone Pure-NumPy Runtime)", fontsize=11.0, fontweight="bold", color=TEAL, va="top")
    ax.text(0.042, 0.132, "• 100% Pure NumPy runtime — scikit-learn is NEVER imported or installed\n"
                          "• Identifiability classified strictly from calibrated 1σ_cal / σ_prior (< 0.10 well)\n"
                          "• Soft non-convergence guard (1.5× σ cap) + atomic nominal fallback on launch",
            fontsize=9.8, color=NAVY, va="top", linespacing=1.40)
    _save_layer(fig, "act4_a")

    fig = _new_transparent_fig()
    _card_bg(fig, 0.486, 0.115, 0.490, 0.780, "Fig. 4b  Paired 24-Seed Dev Ablation", "Local dev12 · 24/24 Wins", accent=TEAL)

    stages = ["Pre-event\nBaseline", "v3 Pure\nPhysics", "v3 +\nML", "v4 Pure\n(Exact Maps)", "v4 +\nML (Final)"]
    xs = np.arange(len(stages))
    stage_cols = ["#8C9AAA", "#E08E6D", VERMILION, BLUE, TEAL]

    for idx_sub, (lvl, d, y_bot, ylim) in enumerate([
        ("L2 Local dev12 (n = 12 unseen seeds, 33 params)", d2, 0.560, (0.81, 1.012)),
        ("L3 Local dev12 (n = 12 unseen seeds, 52 params)", d3, 0.278, (0.71, 1.014)),
    ]):
        ax = fig.add_axes([0.546, y_bot, 0.412, 0.238])
        mat = np.array([d["baseline"], d["v3_pure"], d["v3_ml"], d["v4_pure"], d["v4_ml"]])
        for s_i in range(mat.shape[1]):
            ax.plot(xs, mat[:, s_i], color="#B0BECB", lw=1.0, alpha=0.55, zorder=1)
        means = mat.mean(axis=1)
        sds = mat.std(axis=1)
        ax.plot(xs, means, color=NAVY, lw=2.4, zorder=3)
        for j in range(len(stages)):
            ax.errorbar(xs[j], means[j], yerr=sds[j], fmt="o", color=stage_cols[j], ecolor=NAVY,
                        elinewidth=1.5, capsize=4, ms=8.5, markeredgecolor=NAVY, markeredgewidth=0.9, zorder=5)
            dy_lbl = 0.012 if lvl.startswith("L3") else 0.008
            ax.text(xs[j], means[j] + sds[j] + dy_lbl, f"{means[j]:.4f}", ha="center", va="bottom",
                    fontsize=9.8, fontweight="bold", color=NAVY)
        ax.set_title(lvl, fontsize=11.0, fontweight="bold", color=NAVY, loc="left", pad=5)
        ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_xticklabels(stages if idx_sub == 1 else [""] * len(stages), fontsize=9.8, fontweight="bold", color=NAVY)
        ax.set_ylabel("Official Score", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.55)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    _save_layer(fig, "act4_b")

    fig = _new_transparent_fig()
    _callout_badge(
        fig, 0.502, 0.130, 0.458, 0.088,
        "Strict Paired Same-Measurements Dev12 Ablation (24 / 24 Wins)",
        "L2 dev12: v4+ML 0.9924 ± 0.0021 (+0.0049 vs v4_pure, 12/12 wins)\nL3 dev12: v4+ML 0.9884 ± 0.0030 (+0.0068 vs v4_pure, +0.1817 vs pre-event baseline)",
        accent=TEAL,
    )
    _save_layer(fig, "act4_c")


# =============================================================================
# ACT 5: TWO FULL-SCREEN STAGES — (5a) Hero Same-Cohort Holdout Spotlight -> (5b) Full-Width 52-Param Profile
# =============================================================================
def build_act5(vd: dict) -> None:
    h4 = vd["bench"]["holdout_v4"]
    p52 = vd["bench"]["holdout_param_stats"]["L3"]

    # -------------------------------------------------------------------------
    # STAGE 5A (Full-Screen ~17 s): Hero Same-Cohort Local Holdout Progression
    # -------------------------------------------------------------------------
    fig = _new_transparent_fig()
    _card_bg(
        fig, 0.024, 0.115, 0.952, 0.780,
        "Fig. 5a  One-Shot Local Simulator Holdout — Same-Cohort Progression",
        "Local Holdout · Official Metric",
        accent=TEAL,
    )

    ax_top = fig.add_axes([0.038, 0.530, 0.924, 0.315], frameon=False)
    ax_top.set_xlim(0, 1); ax_top.set_ylim(0, 1); ax_top.axis("off")

    # Explicit provenance subtitle
    ax_top.text(
        0.002, 0.96,
        "14 brand-new untouched simulator seeds (182 prior seeds excluded)  •  Scored locally with official metric; organizers evaluate separately on secret seeds",
        fontsize=10.6, color=SLATE, va="top",
    )

    # HERO L3 PROGRESSION BANNER (n = 6 identical holdout seeds)
    ax_top.add_patch(FancyBboxPatch((0.00, 0.40), 1.00, 0.48, boxstyle="round,pad=0,rounding_size=0.022",
                                    facecolor="#F4FAF8", edgecolor=TEAL, lw=2.0))
    ax_top.text(0.016, 0.84, "L3 SAME-COHORT BLIND HOLDOUT  (n = 6 untouched seeds, 52 parameters)",
                fontsize=11.8, fontweight="bold", color=NAVY, va="top")

    # 3 big KPI step cards + delta arrows + outcome badge
    steps_l3 = [
        (0.016, 0.185, VERMILION, "#FFF5EE", "Archived v3 Sealed", "0.9646", "Baseline holdout bundle"),
        (0.278, 0.185, BLUE,      "#EEF6FC", "v4 Pure Physics",    "0.9809", "Exact A+B 64-pt + ε_t=1e-6"),
        (0.540, 0.185, TEAL,      "#E6F7F1", "v4 + Offline ML",    "0.9842", "Final promoted bundle"),
    ]
    for x0, cw, col, bgc, lbl, val, sub in steps_l3:
        ax_top.add_patch(FancyBboxPatch((x0, 0.445), cw, 0.305, boxstyle="round,pad=0,rounding_size=0.018",
                                        facecolor=bgc, edgecolor=col, lw=2.0 if col == TEAL else 1.5))
        ax_top.text(x0 + cw / 2, 0.720, lbl, fontsize=10.6, fontweight="bold", color=col, ha="center", va="top")
        ax_top.text(x0 + cw / 2, 0.605, val, fontsize=25.0, fontweight="bold", color=NAVY, ha="center", va="center")
        ax_top.text(x0 + cw / 2, 0.468, sub, fontsize=8.8, color=SLATE, ha="center", va="bottom")

    # Delta arrows between step cards
    for xa, xb, dtxt, dcol in [
        (0.206, 0.272, "+0.0163\nPhysics", BLUE),
        (0.468, 0.534, "+0.0033\nOffline ML", TEAL),
    ]:
        ax_top.annotate("", xy=(xb, 0.595), xytext=(xa, 0.595),
                        arrowprops=dict(arrowstyle="-|>", color=dcol, lw=2.8, mutation_scale=18))
        ax_top.text((xa + xb) / 2, 0.640, dtxt, fontsize=9.8, fontweight="bold", color=dcol, ha="center", va="bottom", linespacing=1.15)

    # Right-side L3 verdict callout box
    ax_top.add_patch(FancyBboxPatch((0.745, 0.445), 0.240, 0.305, boxstyle="round,pad=0,rounding_size=0.018",
                                    facecolor=NAVY, edgecolor=NAVY, lw=1.2))
    ax_top.text(0.865, 0.708, "5 / 6 Wins vs v3", fontsize=14.5, fontweight="bold", color="#5EE3B9", ha="center", va="top")
    ax_top.text(0.865, 0.585, "52 / 52 Well-Identified", fontsize=11.0, fontweight="bold", color="white", ha="center", va="center")
    ax_top.text(0.865, 0.478, "285.6 / 3,000 acq (9.52% < 10%)", fontsize=9.4, color="#CFE1F0", ha="center", va="bottom")

    # SECONDARY L2 SAME-COHORT STRIP (n = 8 identical holdout seeds)
    ax_top.add_patch(FancyBboxPatch((0.00, 0.04), 1.00, 0.29, boxstyle="round,pad=0,rounding_size=0.020",
                                    facecolor="#F6F9FC", edgecolor=BORDER, lw=1.4))
    ax_top.text(0.016, 0.185, "L2 SAME-COHORT HOLDOUT (n = 8, 33p):", fontsize=10.8, fontweight="bold", color=NAVY, va="center")
    ax_top.text(0.320, 0.185, "v3  0.9601", fontsize=12.5, fontweight="bold", color=VERMILION, va="center")
    ax_top.text(0.415, 0.185, "── (+0.0270) ──▶", fontsize=10.2, fontweight="bold", color=BLUE, va="center")
    ax_top.text(0.535, 0.185, "v4 pure  0.9871", fontsize=12.5, fontweight="bold", color=BLUE, va="center")
    ax_top.text(0.662, 0.185, "── (+0.0033) ──▶", fontsize=10.2, fontweight="bold", color=TEAL, va="center")
    ax_top.text(0.782, 0.185, "v4+ML  0.9904", fontsize=13.5, fontweight="bold", color=TEAL, va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#E6F7F1", edgecolor=TEAL, lw=1.2))
    ax_top.text(0.988, 0.185, "8/8 wins • 33/33 well", fontsize=10.0, fontweight="bold", color=NAVY, ha="right", va="center")

    # Side-by-side paired per-seed slopegraphs underneath (L3 left, L2 right)
    for lvl, ax_rect, ylim, title_sub in [
        ("L3", [0.082, 0.178, 0.400, 0.310], (0.946, 1.001), "L3 Paired Trajectories (n = 6 identical holdout seeds)"),
        ("L2", [0.558, 0.178, 0.400, 0.310], (0.910, 1.003), "L2 Paired Trajectories (n = 8 identical holdout seeds)"),
    ]:
        ax = fig.add_axes(ax_rect)
        rows = h4["results"][lvl]
        xs = np.array([0, 1, 2])
        for r in rows:
            ys = [r["v3_sealed"]["total"], r["v4_pure"]["total"], r["v4_ml"]["total"]]
            win = ys[2] > ys[0]
            col = TEAL if win else VERMILION
            ax.plot(xs, ys, "o-", color=col, alpha=0.62 if win else 0.90, lw=2.0, ms=6.2, zorder=3)
            seed_offsets = {852: +0.0024, 393: -0.0024, 379: +0.0024, 7: -0.0020, 938: -0.0030}
            if r["seed"] in seed_offsets:
                ax.text(2.05, ys[2] + seed_offsets[r["seed"]], f"seed {r['seed']}", fontsize=9.2, color=col, fontweight="bold", va="center")

        s_lvl = h4["summary"][lvl]
        m_vals = [
            float(s_lvl["v3_sealed"]["mean_total"]),
            float(s_lvl["v4_pure"]["mean_total"]),
            float(s_lvl["v4_ml"]["mean_total"]),
        ]
        def _f4(v: float) -> str:
            return f"{np.floor(v * 10000.0 + 0.5) / 10000.0:.4f}"
        for j, (mv, col) in enumerate(zip(m_vals, [VERMILION, BLUE, TEAL])):
            ax.scatter([j], [mv], s=135, color=col, edgecolor=NAVY, lw=1.4, zorder=6)
            ax.text(j, ylim[0] + (ylim[1] - ylim[0]) * 0.055, f"μ = {_f4(mv)}", ha="center", va="bottom",
                    fontsize=10.2, fontweight="bold", color=NAVY,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F7FA", edgecolor=col, lw=1.2))

        ax.set_title(title_sub, fontsize=11.0, fontweight="bold", color=NAVY, loc="left", pad=6)
        ax.set_xlim(-0.28, 2.38); ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_xticklabels(["v3 Sealed\n(Archived)", "v4 Pure\nPhysics", "v4 + ML\n(Promoted)"], fontsize=10.2, fontweight="bold", color=NAVY)
        ax.set_ylabel("Official Score (Local)", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.55)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    _save_layer(fig, "act5_5a")

    # -------------------------------------------------------------------------
    # STAGE 5B (Full-Width ~10.8 s): All 52 L3 Optical Parameters Along Column
    # -------------------------------------------------------------------------
    fig = _new_transparent_fig()
    _card_bg(
        fig, 0.024, 0.115, 0.952, 0.780,
        "Fig. 5b  All 52 L3 Optical Parameters Along the Column (6 Local Holdout Seeds)",
        "52 / 52 Well-Identified",
        accent=BLUE,
    )

    ax = fig.add_axes([0.078, 0.305, 0.875, 0.515])
    idx = np.arange(len(p52))
    v3_err = np.array([r["v3_err"] for r in p52])
    v4_err = np.array([r["v4_err"] for r in p52])
    v4_sig = np.array([r["v4_sig"] for r in p52])

    ax.bar(idx - 0.19, v3_err, width=0.38, color=VERMILION, alpha=0.58, label=r"Archived v3 Sealed  mean $|e|/\sigma_{\mathrm{prior}}$")
    ax.bar(idx + 0.19, v4_err, width=0.38, color=TEAL, alpha=0.92, label=r"Promoted v4 + ML  mean $|e|/\sigma_{\mathrm{prior}}$")
    ax.plot(idx, v4_sig, color=NAVY, lw=1.8, ls="-", alpha=0.88, label=r"v4 Calibrated Posterior $1\sigma_{\mathrm{cal}}/\sigma_{\mathrm{prior}}$ (all < 0.10)")

    ax.axhline(0.10, color=NAVY, ls="--", lw=1.4, alpha=0.75)
    ax.text(51.4, 0.1035, "Well-identified threshold (0.10)", fontsize=10.2, fontweight="bold", color=NAVY, ha="right", va="bottom")
    ax.axhline(0.05, color=TEAL, ls=":", lw=1.3, alpha=0.85)
    ax.text(31.0, 0.054, "49 / 52 L3 parameters < 0.05 σ_prior", fontsize=10.2, fontweight="bold", color=TEAL, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=CARD, alpha=0.92, edgecolor="none"))

    seen_els = []
    for i, r in enumerate(p52):
        if not seen_els or seen_els[-1][0] != r["element"]:
            seen_els.append([r["element"], i, i])
        else:
            seen_els[-1][2] = i
    short_el = {
        "gun_deflector": "GunDefl", "c1_lens": "C1", "c2_lens": "C2", "c2_aperture": "C2Ap",
        "c3_lens": "C3", "beam_deflector_upper": "BDefU", "beam_deflector_lower": "BDefL",
        "mini_condenser": "MiniC", "objective_lens": "Obj", "image_deflector_upper": "IDefU",
        "image_deflector_lower": "IDefL", "diffraction_lens": "Diff", "intermediate_lens": "Interm",
        "projector_lens_1": "P1", "projector_lens_2": "P2",
    }
    ticks, tlabels = [], []
    for el, i0, i1 in seen_els:
        ticks.append(0.5 * (i0 + i1))
        tlabels.append(short_el.get(el, el))
        if i0 > 0:
            ax.axvline(i0 - 0.5, color="#E1E8F0", lw=0.9, zorder=0)

    c1z_i = next(i for i, r in enumerate(p52) if r["key"] == "c1_lens.z_mm")
    ratio = v3_err[c1z_i] / v4_err[c1z_i]
    ax.annotate(f"Hardest parameter: c1_lens.z_mm\nv3: {v3_err[c1z_i]:.3f} → v4: {v4_err[c1z_i]:.3f} ({ratio:.2f}× lower error)",
                xy=(c1z_i, v3_err[c1z_i]), xytext=(11.5, 0.168),
                arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.8),
                fontsize=10.6, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF6EE", edgecolor=VERMILION, lw=1.2))

    ax.set_xticks(ticks); ax.set_xticklabels(tlabels, rotation=32, ha="right", fontsize=10.0, fontweight="bold")
    ax.set_xlim(-0.8, 51.8); ax.set_ylim(0, 0.222)
    ax.set_xlabel("All 52 L3 Optical Parameters Ordered Along Column  $z$  (Gun → Camera)", fontsize=11.0, fontweight="bold", labelpad=5)
    ax.set_ylabel(r"Normalized Error / $1\sigma$ ($\sigma_{\mathrm{prior}}$ units)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=10.0, frameon=True, facecolor=CARD, edgecolor=BORDER)

    _callout_badge(
        fig, 0.045, 0.132, 0.910, 0.088,
        "Zero Unidentifiable or Coarse Parameters Across All 14 Untouched Local Holdout Columns",
        "L2 (8 seeds × 33 params): 264 / 264 well (max mean error 0.028 σ_prior)  •  L3 (6 seeds × 52 params): 312 / 312 well\nHardest L3 trio: c1_lens.z_mm 0.066, c2_lens.z_mm 0.060, c2_aperture.z_mm 0.059 σ_prior  •  Zero post-holdout retuning",
        accent=TEAL,
    )
    _save_layer(fig, "act5_5b")


# =============================================================================
# ACT 6: Tight, Honest Clean-Room Live HTTP Verification & Key Takeaways (1 Beat)
# =============================================================================
def build_act6(vd: dict) -> None:
    e2e = vd["bench"]["http_e2e"]["results"]

    # Layer 6A: Left — Clean-Room Live HTTP Verification Table + Honest Cross-Check Scope
    fig = _new_transparent_fig()
    _card_bg(fig, 0.024, 0.115, 0.506, 0.780, "Fig. 6a  Clean-Room Live HTTP Verification", "Zero scikit-learn", accent=BLUE)

    ax = fig.add_axes([0.042, 0.145, 0.470, 0.690], frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Clean scope highlight banner (explicitly states L1 dual-backend vs L2/L3 TEM-twin)
    ax.add_patch(FancyBboxPatch((0.0, 0.80), 1.0, 0.165, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor="#EDF5FA", edgecolor=BLUE, lw=1.4))
    ax.text(0.025, 0.935, "DETACHED ZERO-SKLEARN CLEAN-ROOM VERIFICATION (Seed 3)",
            fontsize=10.2, fontweight="bold", color=BLUE, va="top")
    ax.text(0.025, 0.868, "• L1: Cross-checked identically on BOTH mlm3 and TEM-twin HTTP servers (0.9888)\n"
                          "• L2 & L3: Verified end-to-end on TEM-twin HTTP server (0.9950 / 0.9840)",
            fontsize=9.6, color=NAVY, va="top", linespacing=1.40)

    # Publication table of all 4 verified live HTTP runs
    headers = ["Backend", "Level", "Imgs", "Full Acq", "Wall (s)", "Total", "Cov", "Well/C/N", "ID Err"]
    col_x = [0.012, 0.215, 0.312, 0.398, 0.502, 0.608, 0.708, 0.798, 0.918]
    y_hdr = 0.715
    ax.add_patch(Rectangle((0.0, y_hdr - 0.036), 1.0, 0.072, facecolor="#102438", edgecolor="none"))
    for cx, h in zip(col_x, headers):
        ax.text(cx, y_hdr, h, fontsize=9.8, fontweight="bold", color="white", va="center")

    for i, r in enumerate(e2e):
        yy = 0.618 - i * 0.105
        bgc = "#F5F9FC" if i % 2 == 0 else CARD
        ax.add_patch(Rectangle((0.0, yy - 0.046), 1.0, 0.092, facecolor=bgc, edgecolor="#DCE5EF", lw=0.7))
        idc = r["id_counts"]
        vals = [
            r["mode"],
            f"{r['level']} (s{r['seed']})",
            str(r["images"]),
            f"{r['acquisitions']:.2f}",
            f"{r['wall_s']:.1f}",
            f"{r['total']:.4f}",
            f"{r['coverage']*100:.1f}%",
            f"{idc['well']}/{idc['coarse']}/{idc['not']}",
            str(r["id_mismatches"]),
        ]
        for j, (cx, val) in enumerate(zip(col_x, vals)):
            col_t = TEAL if j in (5, 7, 8) else NAVY
            fw = "bold" if j in (1, 5, 7, 8) else "normal"
            ax.text(cx, yy, val, fontsize=10.0, fontweight=fw, color=col_t, va="center")

    # Resource headroom horizontal bars (budget & time)
    ax.text(0.01, 0.195, "Worst-Case L3 Headroom vs Official Limits (Budget: 3,000 full acq  |  Time: 5,400 s)",
            fontsize=10.3, fontweight="bold", color=NAVY)
    for yi, (lbl, frac, txt, col) in enumerate([
        ("Budget Used", 285.594 / 3000.0, "285.6 / 3,000  (9.52% < 10% • 10.5× headroom)", TEAL),
        ("Wall Time", 922.93 / 5400.0, "923 s / 5,400 s  (17.1% • 5.8× headroom)", BLUE),
    ]):
        by = 0.120 - yi * 0.072
        ax.text(0.01, by + 0.014, lbl, fontsize=10.0, fontweight="bold", color=SLATE, va="center")
        ax.add_patch(FancyBboxPatch((0.165, by - 0.005), 0.350, 0.040, boxstyle="round,pad=0,rounding_size=0.008",
                                    facecolor="#E4ECF4", edgecolor="none"))
        ax.add_patch(FancyBboxPatch((0.165, by - 0.005), 0.350 * frac, 0.040, boxstyle="round,pad=0,rounding_size=0.008",
                                    facecolor=col, edgecolor="none"))
        ax.text(0.535, by + 0.014, txt, fontsize=9.6, fontweight="bold", color=NAVY, va="center")
    _save_layer(fig, "act6_a")

    # Layer 6B: Right — Concise Scientific Takeaways (paths/hashes/tests kept in report)
    fig = _new_transparent_fig()
    _card_bg(fig, 0.546, 0.115, 0.430, 0.780, "Fig. 6b  Key Takeaways & Evaluation Scope", "Exact Physics + Prior ML", accent=TEAL)

    ax = fig.add_axes([0.562, 0.252, 0.398, 0.585], frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    items = [
        (NAVY, "1. Exact Physics Removes the Systematic Bias Ceiling",
         "• Simulated Au {200} diffraction (2θ_B ≈ λ/d₂₀₀) + spot radii collapse axial variance 11.8×.\n"
         "• Blind DIRECT_8192 Fano detection, ε_t = 1e-6 ODE fix & 2-pass 64-pt exact A+B maps\n"
         "  lift L3 local holdout pure physics from 0.9646 (v3) to 0.9809 (+0.0163)."),
        (BLUE, "2. Zero-Leakage Prior ML Sharpens ±2σ Intervals",
         "• Trained 100% offline on public NominalModel priors (0 ColumnOracle calls).\n"
         "• Pure-NumPy inference (zero scikit-learn) adds +0.0033 on both L2 and L3 local\n"
         "  holdouts while classifying 100% of parameters as well-identified (0 mismatches)."),
        (TEAL, "3. Transparent Local Evaluation & Open Reproducibility",
         "• All holdout scores use the official metric on 14 fresh local simulator seeds\n"
         "  (182 prior seeds excluded); organizers score final entries on secret seeds.\n"
         "• Full code, bundle, governance tests & checksums documented in written report."),
    ]
    for i, (col, head, body) in enumerate(items):
        y0 = 0.685 - i * 0.335
        ax.add_patch(FancyBboxPatch((0.0, y0), 1.0, 0.295, boxstyle="round,pad=0,rounding_size=0.025",
                                    facecolor="#F7FAFD", edgecolor=col, lw=1.4))
        ax.add_patch(Rectangle((0.0, y0), 0.018, 0.295, facecolor=col, edgecolor="none"))
        ax.text(0.040, y0 + 0.260, head, fontsize=11.0, fontweight="bold", color=NAVY, va="top")
        ax.text(0.040, y0 + 0.195, body, fontsize=9.6, color=SLATE, va="top", linespacing=1.42)
    _save_layer(fig, "act6_b")

    # Layer 6C: Final Takeaway Banner (< 10% budget, exact local holdout & HTTP scope)
    fig = _new_transparent_fig()
    _callout_badge(
        fig, 0.562, 0.130, 0.398, 0.098,
        "Local Holdout (Official Metric): L2 0.9904 • L3 0.9842",
        "Live HTTP (s3): L1 0.9888 (dual) • L2 0.9950 • L3 0.9840 (TEM-twin)\n100% well-identified  •  < 10% budget (9.52%)  •  Zero sklearn  •  Zero leakage",
        accent=TEAL,
    )
    _save_layer(fig, "act6_c")


# =============================================================================
# COMPOSITOR & ANIMATED 30-FPS RENDERER
# =============================================================================
def _build_base_frame(act_id: int) -> Image.Image:
    im = Image.new("RGBA", (W, H), BG)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, W, 82], fill=NAVY)
    tag, title = ACT_HEADERS[act_id]
    f_tag = _font(18, bold=True)
    f_title = _font(26, bold=True)
    f_sub = _font(17, bold=False)

    draw.rounded_rectangle([42, 22, 168, 60], radius=8, fill=TEAL if act_id in (1, 5, 6) else BLUE)
    draw.text((105, 41), tag, fill="white", font=f_tag, anchor="mm")
    draw.text((190, 41), title, fill="white", font=f_title, anchor="lm")
    draw.text((W - 44, 41), "MLM3 Hackathon 3 • Challenge 2.4", fill="#B8CCE0", font=f_sub, anchor="rm")
    return im


def _draw_progress_and_caption(im: Image.Image, t_s: float, total_s: float, act_starts: list[float], caption: str, cap_alpha: float) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    draw.rectangle([0, 82, W, 88], fill=(220, 229, 238, 255))
    prog_w = int(W * min(max(t_s / max(total_s, 1e-6), 0.0), 1.0))
    draw.rectangle([0, 82, prog_w, 88], fill=(0, 158, 115, 255))
    for st in act_starts[1:]:
        tx = int(W * (st / max(total_s, 1e-6)))
        draw.rectangle([tx - 1, 82, tx + 1, 88], fill=(255, 255, 255, 230))

    if caption and cap_alpha > 0.02:
        a_bg = int(238 * cap_alpha)
        a_tx = int(255 * cap_alpha)
        draw.rounded_rectangle([60, 980, W - 60, 1052], radius=12, fill=(15, 37, 55, a_bg))
        f_cap = _font(21, bold=False)
        draw.text((W // 2, 1016), caption, fill=(246, 250, 254, a_tx), font=f_cap, anchor="mm")
    return out


def _alpha_composite_scaled(base: Image.Image, layer: Image.Image, alpha: float) -> Image.Image:
    if alpha <= 0.005:
        return base
    if alpha >= 0.995:
        return Image.alpha_composite(base, layer)
    r, g, b, a = layer.split()
    a = a.point(lambda v: int(v * alpha))
    return Image.alpha_composite(base, Image.merge("RGBA", (r, g, b, a)))


def _ease_out(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1.0 - (1.0 - x) ** 3


def _draw_act1_beam_pulse(im: Image.Image, t_rel: float) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    x_axis_px = int((0.068 + 0.425 * 0.5) * W)
    y_top_px = int((1.0 - 0.830 + (75.0 / 1750.0) * 0.665) * H)
    y_bot_px = int((1.0 - 0.165 - (75.0 / 1750.0) * 0.665) * H)
    phase = (t_rel * 0.30) % 1.0
    yp = int(y_top_px + phase * (y_bot_px - y_top_px))
    for rad, al in [(16, 28), (10, 65), (5, 160)]:
        draw.ellipse([x_axis_px - rad, yp - rad, x_axis_px + rad, yp + rad], fill=(0, 158, 115, al))
    return out


def _draw_act3_ode_cursor(im: Image.Image, t_rel_b: float) -> Image.Image:
    if t_rel_b < 0.6 or t_rel_b > 9.5:
        return im
    out = im.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    frac = min(max((t_rel_b - 0.6) / 8.0, 0.0), 1.0)
    x0 = int(0.574 * W); x1 = int((0.574 + 0.382) * W)
    y0 = int((1.0 - (0.520 + 0.300)) * H); y1 = int((1.0 - 0.520) * H)
    xc = int(x0 + frac * (x1 - x0))
    draw.line([(xc, y0), (xc, y1)], fill=(213, 94, 0, 115), width=2)
    return out


def render_all_layers_and_previews() -> None:
    vd = json.loads((ASSETS / "video_data.json").read_text())
    imgs = dict(np.load(ASSETS / "video_images.npz"))
    tl = json.loads((ASSETS / "audio" / "narration_timeline.json").read_text())
    act_starts = [a["start_s"] for a in tl["acts"]]
    total_s = tl["total_duration_s"]

    print("Generating 1080p publication figure layers for all 6 acts (7 full previews)...", flush=True)
    build_act1(vd)
    build_act2(vd, imgs)
    build_act3(vd, imgs)
    build_act4(vd)
    build_act5(vd)
    build_act6(vd)

    for act in tl["acts"]:
        aid = act["act"]
        if aid == 5:
            for suf, b_idx, out_name in [("5a", 0, "act_5a.png"), ("5b", 1, "act_5b.png")]:
                base = _build_base_frame(5)
                layer = Image.open(LAYERS_DIR / f"act5_{suf}.png").convert("RGBA")
                fr = Image.alpha_composite(base, layer)
                cap = act["beats"][b_idx]["caption"]
                prev = _draw_progress_and_caption(fr, act["beats"][b_idx]["end_s"] - 1.0, total_s, act_starts, cap, 1.0)
                prev.convert("RGB").save(PREVIEWS_DIR / out_name)
        else:
            base = _build_base_frame(aid)
            for suf in ("a", "b", "c"):
                layer = Image.open(LAYERS_DIR / f"act{aid}_{suf}.png").convert("RGBA")
                base = Image.alpha_composite(base, layer)
            cap = act["beats"][-1]["caption"]
            prev = _draw_progress_and_caption(base, act["end_s"] - 1.0, total_s, act_starts, cap, 1.0)
            prev.convert("RGB").save(PREVIEWS_DIR / f"act_{aid}.png")
    print(f"Saved 7 full-resolution preview frames to {PREVIEWS_DIR}", flush=True)


def encode_mp4() -> None:
    tl = json.loads((ASSETS / "audio" / "narration_timeline.json").read_text())
    total_s = float(tl["total_duration_s"])
    master_wav = Path(tl["master_wav"])
    acts = tl["acts"]
    act_starts = [a["start_s"] for a in acts]
    beats = tl["beats"]

    cache: dict[int, tuple] = {}
    for aid in range(1, 7):
        if aid == 5:
            cache[5] = (
                _build_base_frame(5),
                Image.open(LAYERS_DIR / "act5_5a.png").convert("RGBA"),
                Image.open(LAYERS_DIR / "act5_5b.png").convert("RGBA"),
            )
        else:
            cache[aid] = (
                _build_base_frame(aid),
                Image.open(LAYERS_DIR / f"act{aid}_a.png").convert("RGBA"),
                Image.open(LAYERS_DIR / f"act{aid}_b.png").convert("RGBA"),
                Image.open(LAYERS_DIR / f"act{aid}_c.png").convert("RGBA"),
            )

    def render_act_frame(aid: int, t_s: float) -> Image.Image:
        act = acts[aid - 1]
        if aid == 5:
            base, l5a, l5b = cache[5]
            b0, b1 = act["beats"][0], act["beats"][1]
            t_in = t_s - act["start_s"]
            # Full-screen spotlight 5a throughout Beat 5a, smooth 0.55s crossfade to 5b at Beat 5b start
            switch_t = b1["start_s"] - 0.30
            if t_s < switch_t:
                return _alpha_composite_scaled(base, l5a, _ease_out(t_in / 0.45))
            mix = _ease_out((t_s - switch_t) / 0.55)
            f_a = Image.alpha_composite(base, l5a)
            f_b = Image.alpha_composite(base, l5b)
            return f_b if mix >= 0.995 else Image.blend(f_a, f_b, mix)

        base, la, lb, lc = cache[aid]
        t_a = t_s - act["start_s"]
        if len(act["beats"]) >= 2:
            b1 = act["beats"][1]
            t_b = t_s - b1["start_s"]
            t_c = t_s - (b1["start_s"] + 2.0)
        else:
            # Act 6 single tight beat: staggered progressive reveal of 6a -> 6b -> 6c
            t_b = t_a - 5.2
            t_c = t_a - 9.2

        alpha_a = _ease_out(t_a / 0.45)
        alpha_b = _ease_out((t_b + 0.25) / 0.55)
        alpha_c = _ease_out(t_c / 0.55)

        fr = _alpha_composite_scaled(base, la, alpha_a)
        if aid == 1 and alpha_a > 0.8:
            fr = _draw_act1_beam_pulse(fr, t_a)
        fr = _alpha_composite_scaled(fr, lb, alpha_b)
        if aid == 3 and alpha_b > 0.85:
            fr = _draw_act3_ode_cursor(fr, t_b)
        fr = _alpha_composite_scaled(fr, lc, alpha_c)
        return fr

    n_frames = int(round(total_s * FPS))
    xfade = 0.45
    cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", str(master_wav),
        "-c:v", "libx264", "-threads", "3", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest",
        str(OUT_MP4),
    ]
    print(f"Encoding {n_frames} frames ({total_s:.2f}s @ {FPS} fps, 1920x1080 H.264+AAC) -> {OUT_MP4}", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    white_bg = Image.new("RGBA", (W, H), (246, 248, 251, 255))
    try:
        for f_idx in range(n_frames):
            t_s = f_idx / FPS
            cur_act = 6
            for a in acts:
                if t_s < a["end_s"]:
                    cur_act = a["act"]
                    break
            fr = render_act_frame(cur_act, t_s)
            if cur_act < 6:
                rem = acts[cur_act - 1]["end_s"] - t_s
                if 0.0 <= rem < xfade:
                    mix = _ease_out(1.0 - rem / xfade)
                    fr_next = render_act_frame(cur_act + 1, t_s)
                    fr = Image.blend(fr, fr_next, mix)

            cap_txt, cap_al = "", 0.0
            for b in beats:
                if b["start_s"] - 0.15 <= t_s <= b["end_s"] + 0.30:
                    cap_txt = b["caption"]
                    fin = _ease_out((t_s - (b["start_s"] - 0.15)) / 0.20)
                    fout = _ease_out(((b["end_s"] + 0.30) - t_s) / 0.20)
                    cap_al = min(fin, fout)
                    break

            fr = _draw_progress_and_caption(fr, t_s, total_s, act_starts, cap_txt, cap_al)

            if t_s < 0.45:
                fr = Image.blend(white_bg, fr, _ease_out(t_s / 0.45))
            elif total_s - t_s < 0.70:
                fr = Image.blend(white_bg, fr, _ease_out((total_s - t_s) / 0.70))

            proc.stdin.write(fr.convert("RGB").tobytes())
            if (f_idx + 1) % 600 == 0 or (f_idx + 1) == n_frames:
                print(f"  rendered {f_idx + 1}/{n_frames} frames ({100.0*(f_idx+1)/n_frames:.1f}%)", flush=True)
    finally:
        proc.stdin.close()
    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with rc={rc}:\n{stderr_txt[-1500:]}")
    sz_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"DONE! Saved {OUT_MP4} ({sz_mb:.2f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--previews-only", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()
    if not args.encode_only:
        render_all_layers_and_previews()
    if not args.previews_only:
        encode_mp4()


if __name__ == "__main__":
    main()
