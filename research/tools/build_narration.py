#!/usr/bin/env python3
"""Synthesize 11-beat natural-pace (+0%, zero atempo speedup) neural TTS narration (~2:00).

Voice: en-US-AndrewMultilingualNeural at calm natural speaking rate (+0%, no speedup),
silence-trimmed and broadcast-normalized (-16 LUFS) into master_narration.wav.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path

import edge_tts
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = ROOT / "runs" / "titan_next" / "video_assets" / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

VOICE = "en-US-AndrewMultilingualNeural"
RATE = "+0%"  # Calm, natural researcher speaking rate (zero post-hoc speedup)

# 11 concise, unhurried academic beats (~222 words -> ~116-123 s = ~2:00 at natural +0% pace).
# (act_id, beat_id, spoken_tts_text, on_screen_caption)
BEATS = [
    # Act 1: Problem Formulation & Headline Local Holdout Outcomes
    (1, "1a",
     "In Challenge two-point-four, we infer fifty-two hidden Titan three-hundred optical parameters and one-sigma uncertainties strictly from public camera images.",
     "Challenge 2.4: Inferring 52 hidden Titan 300 optical parameters + 1σ uncertainties strictly from public camera images."),
    (1, "1b",
     "On fourteen untouched local holdout columns under the official metric, version-four reaches point-nine-nine-zero on L2 and point-nine-eight-four on L3 under ten percent budget.",
     "Local simulator holdout · official metric: L2 = 0.9904 (n=8)  |  L3 = 0.9842 (n=6)  |  100% well  |  < 10% budget (9.52%)."),

    # Act 2: Physics Diagnosis I — Axial Null Mode & Simulated Au {200} Diffraction
    (2, "2a",
     "Fisher analysis on the public nominal model explains why specimen-out scans stall: downstream lenses share a unit-variance axial translation null mode.",
     "Specimen-out centroid scans suffer a rigid-body axial-shift null mode (max z-covariance eigenvalue = 1.000)."),
    (2, "2b",
     "Inserting the simulated gold crystal with C1 and C2 off yields four-fold two-hundred Bragg satellites, collapsing axial variance nearly twelve-fold alongside spot radii.",
     "Simulated Au [001] {200} diffraction (2θ_B ≈ λ/d_200) + spot radii collapse max axial variance 11.8× (1.000 → 0.084)."),

    # Act 3: Physics Diagnosis II — DIRECT_8192 + ODE Bug + Exact-Map Defect Correction
    (3, "3a",
     "We also fix two simulator pathologies blindly: detecting eight-thousand-ray Monte Carlo fallbacks from single-ray pixel peaks, and repairing a paraxial-map ODE bug.",
     "Public DIRECT_8192 detection (65.6% 1·w single-ray peak, Fano 16.3 vs 2.5) + emtwin _paraxial_map ε_t = 1e-9 spike fix."),
    (3, "3b",
     "Raising epsilon-t to ten-to-the-minus-six removes three-thousand-micron-per-sigma spikes, and sixty-four-point exact-map defect correction lifts pure physics to point-nine-eight-seven on L2 and point-nine-eight-two on L3.",
     "ε_t = 1e-6 smooths 3,258 µm/σ spikes; 2-pass 64-pt exact A+B defect correction lifts dev12 pure physics to L2 = 0.9874, L3 = 0.9815."),

    # Act 4: Zero-Leakage Offline NominalModel ML + dev12 Paired Ablation
    (4, "4a",
     "Without calling ColumnOracle, we train three pure-NumPy models offline on NominalModel priors: a warm-starter, a two-frame residual model, and a two-sigma interval calibrator.",
     "Zero-leakage offline ML on public NominalModel prior (0 ColumnOracle calls): pure-NumPy ML-1 / ML-2 / ±2σ Winkler ML-3."),
    (4, "4b",
     "Across twenty-four unseen development columns, version-four plus ML improves every seed, reaching point-nine-nine-two on L2 and point-nine-eight-eight on L3.",
     "Paired dev12 local ablation (24 unseen seeds): v4+ML wins 12/12 on L2 (0.9924) and 12/12 on L3 (0.9884; +0.1817 vs baseline)."),

    # Act 5a (Full-Screen Spotlight): Same-Cohort Local Holdout Progression
    (5, "5a",
     "On the exact same six untouched L3 local holdout seeds, version-three scores point-nine-six-four-six, version-four pure physics reaches point-nine-eight-zero-nine, and offline ML adds point-zero-zero-three-three to reach point-nine-eight-four-two, winning five of six.",
     "Same-cohort L3 local holdout (n=6): v3 0.9646 → v4 pure 0.9809 (+0.0163) → v4+ML 0.9842 (+0.0033; 5/6 wins vs v3)."),

    # Act 5b (Full-Width Profile): All 52 L3 Parameters Along the Column
    (5, "5b",
     "All fifty-two L3 parameters are well identified, with forty-nine under point-zero-five prior sigma and C1 axial error cut two-and-a-half-fold to point-zero-six-six.",
     "52/52 L3 parameters well-identified (49/52 < 0.05 σ_prior); hardest c1_lens.z_mm cut 2.49× on holdout (0.164 → 0.066 σ_prior)."),

    # Act 6 (Tight Closing): Clean-Room Live HTTP Verification & Takeaway
    (6, "6a",
     "Finally, our zero-scikit-learn bundle passes live HTTP verification: Level one cross-checked identically on mlm3 and TEM-twin at point-nine-eight-nine, and Levels two and three on TEM-twin at point-nine-nine-five and point-nine-eight-four. Thank you.",
     "Clean-room zero-sklearn live HTTP: L1 cross-checked (mlm3 & TEM-twin, 0.9888); L2 (0.9950) & L3 (0.9840) on TEM-twin  |  < 10% budget."),
]


def _probe_duration(path: Path) -> float:
    cp = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s+(\d+):(\d+):(\d+\.\d+)", cp.stderr)
    if not m:
        raise RuntimeError(f"Could not parse duration for {path}:\n{cp.stderr}")
    return int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))


async def _synth_one(bid: str, spoken: str, mp3: Path) -> None:
    if mp3.exists() and mp3.stat().st_size > 2000:
        return
    last_err = None
    for attempt in range(1, 10):
        try:
            comm = edge_tts.Communicate(spoken, voice=VOICE, rate=RATE)
            await asyncio.wait_for(comm.save(str(mp3)), timeout=38.0)
            if mp3.exists() and mp3.stat().st_size > 2000:
                return
        except Exception as exc:
            last_err = exc
            wait = min(1.5 * attempt, 6.0)
            print(f"    [{bid}] retry {attempt}/9 after {wait:.1f}s ({type(exc).__name__})", flush=True)
            await asyncio.sleep(wait)
    raise RuntimeError(f"Failed to synthesize beat {bid} after 9 attempts: {last_err}")


async def synth_all() -> list[dict]:
    sig_file = AUDIO_DIR / "script_sig_v5.json"
    cur_sig = {bid: f"{VOICE}|{RATE}|{spoken}" for _, bid, spoken, _ in BEATS}
    old_sig = json.loads(sig_file.read_text()) if sig_file.exists() else {}
    for bid, txt in cur_sig.items():
        if old_sig.get(bid) != txt:
            p = AUDIO_DIR / f"v5_beat_{bid}.mp3"
            if p.exists():
                p.unlink()
    sig_file.write_text(json.dumps(cur_sig, indent=2))

    sem = asyncio.Semaphore(3)  # Bounded <= 3 concurrent TTS requests

    async def synth_wrapped(act: int, bid: str, spoken: str, caption: str) -> dict:
        mp3 = AUDIO_DIR / f"v5_beat_{bid}.mp3"
        wav = AUDIO_DIR / f"v5_beat_{bid}.wav"
        async with sem:
            await _synth_one(bid, spoken, mp3)
        subprocess.run([
            FFMPEG, "-y", "-i", str(mp3),
            "-af", "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-48dB:stop_periods=-1:stop_duration=0.08:stop_threshold=-48dB",
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(wav),
        ], check=True, capture_output=True)
        dur = _probe_duration(wav)
        print(f"  [{bid}] {dur:5.2f}s | {caption[:78]}", flush=True)
        return {
            "act": act,
            "beat_id": bid,
            "spoken": spoken,
            "caption": caption,
            "wav": str(wav),
            "speech_s": round(dur, 4),
        }

    meta = list(await asyncio.gather(*(synth_wrapped(a, b, s, c) for a, b, s, c in BEATS)))
    return meta


def assemble_master_audio(meta: list[dict]) -> dict:
    t = 0.55
    timeline = []
    concat_parts = []

    def make_silence(dur_s: float, tag: str) -> Path:
        p = AUDIO_DIR / f"v5_sil_{tag}.wav"
        subprocess.run([
            FFMPEG, "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
            "-t", f"{dur_s:.4f}", "-c:a", "pcm_s16le", str(p),
        ], check=True, capture_output=True)
        return p

    concat_parts.append(make_silence(0.55, "open"))
    for i, b in enumerate(meta):
        start_s = t
        end_s = start_s + b["speech_s"]
        concat_parts.append(Path(b["wav"]))
        t = end_s
        if i + 1 < len(meta):
            next_act = meta[i + 1]["act"]
            if b["beat_id"] == "5a":
                gap = 0.85
            elif next_act != b["act"]:
                gap = 0.65
            else:
                gap = 0.35
        else:
            gap = 1.40
        concat_parts.append(make_silence(gap, f"gap_{i:02d}"))
        t += gap
        timeline.append({
            **b,
            "start_s": round(start_s, 4),
            "end_s": round(end_s, 4),
            "slot_end_s": round(t, 4),
        })

    acts = []
    for act_id in range(1, 7):
        ab = [x for x in timeline if x["act"] == act_id]
        a_start = 0.0 if act_id == 1 else acts[-1]["end_s"]
        a_end = ab[-1]["slot_end_s"] - (0.30 if act_id < 6 else 0.0)
        acts.append({
            "act": act_id,
            "start_s": round(a_start, 4),
            "end_s": round(a_end, 4),
            "duration_s": round(a_end - a_start, 4),
            "beats": ab,
        })

    list_file = AUDIO_DIR / "v5_concat_list.txt"
    list_file.write_text("\n".join(f"file '{p.as_posix()}'" for p in concat_parts) + "\n")
    raw_master = AUDIO_DIR / "master_raw.wav"
    norm_master = AUDIO_DIR / "master_narration.wav"
    subprocess.run([
        FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
        "-c:a", "pcm_s16le", str(raw_master),
    ], check=True, capture_output=True)

    subprocess.run([
        FFMPEG, "-y", "-i", str(raw_master),
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(norm_master),
    ], check=True, capture_output=True)

    total_s = _probe_duration(norm_master)
    manifest = {
        "voice": VOICE,
        "rate": RATE,
        "atempo": 1.0,
        "total_duration_s": round(total_s, 4),
        "master_wav": str(norm_master),
        "acts": acts,
        "beats": timeline,
    }
    (AUDIO_DIR / "narration_timeline.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nMaster narration assembled (natural pace, tempo=1.0): {norm_master} | total = {total_s:.2f} s ({int(total_s//60)}:{total_s%60:05.2f})")
    for a in acts:
        print(f"  Act {a['act']}: {a['start_s']:6.2f}s -> {a['end_s']:6.2f}s ({a['duration_s']:5.2f}s)")
    return manifest


def main() -> None:
    print(f"Synthesizing {len(BEATS)} beats with {VOICE} (rate={RATE}, zero speedup)...", flush=True)
    meta = asyncio.run(synth_all())
    assemble_master_audio(meta)


if __name__ == "__main__":
    main()
