"""Render the local data film on macOS with Chrome, say and FFmpeg."""

import json
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs/validation"
TMP = ROOT / ".scratch/p0/film"
TMP.mkdir(parents=True, exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 24


def sound(i, line):
    p = TMP / f"{i}.aiff"
    subprocess.run(
        ["say", "-v", "Samantha", "-r", "165", "-o", str(p), line], check=True
    )
    info = subprocess.check_output(["afinfo", str(p)], text=True)
    return float(re.search(r"estimated duration: ([.\d]+)", info)[1])


def timestamp(t):
    ms = round(t * 1000)
    return f"00:{ms // 60000:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main():
    cues = []
    start = 0.5
    for chapter, part in enumerate(
        (HERE / "narration.txt").read_text().strip().split("\n\n")
    ):
        for line in part.splitlines():
            duration = sound(len(cues), line)
            cues.append(
                {"start": start, "duration": duration, "chapter": chapter, "text": line}
            )
            start += duration + 0.14
        start += 0.32
    length = start + 1.0
    subtitle = []
    args = []
    filters = []
    for i, c in enumerate(cues):
        args += ["-i", str(TMP / f"{i}.aiff")]
        filters.append(f"[{i}:a]adelay={round(c['start'] * 1000)}:all=1[a{i}]")
        subtitle.append(
            f"{i + 1}\n{timestamp(c['start'])} --> {timestamp(c['start'] + c['duration'])}\n{c['text']}\n"
        )
    (OUT / "Titan.srt").write_text("\n".join(subtitle))
    filters.append(
        "".join(f"[a{i}]" for i in range(len(cues)))
        + f"amix=inputs={len(cues)}:normalize=0,apad=whole_dur={length},alimiter=limit=0.95[a]"
    )
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            *args,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[a]",
            "-ar",
            "44100",
            str(TMP / "sound.wav"),
        ],
        check=True,
    )
    bank = json.loads((OUT / "L1/364/design/measurements.json").read_text())
    html = (
        (HERE / "film.html")
        .read_text()
        .replace("__DATA__", (OUT / "summary.json").read_text())
        .replace("__CUES__", json.dumps(cues))
        .replace("__DURATION__", str(length))
        .replace("__BEAM__", json.dumps([r["xy_um"] for r in bank["rows"]]))
    )
    (TMP / "film.html").write_text(html)
    with sync_playwright() as browser_api:
        browser = browser_api.chromium.launch(
            executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            headless=True,
        )
        page = browser.new_page(
            viewport={"width": 1600, "height": 900}, device_scale_factor=1.2
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((TMP / "film.html").as_uri())
        for i, c in enumerate(cues):
            page.evaluate("t=>seek(t)", c["start"] + 1.5)
            boxes = page.evaluate(
                """() => [document.getElementById('canvas').getBoundingClientRect().bottom,document.getElementById('words').offsetHeight,document.querySelector('main').scrollWidth]"""
            )
            print(i, boxes, flush=True)
            if errors or boxes[0] > 759 or boxes[1] > 130 or boxes[2] > 1600:
                raise RuntimeError((i, boxes, errors))
            if i in (3, 6, 7, 11, 14, 19, 21):
                page.screenshot(path=str(TMP / f"preview-{i}.png"))
        proc = subprocess.Popen(
            [
                FFMPEG,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-i",
                str(TMP / "sound.wav"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(OUT / "Titan.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        last = None
        try:
            for n in range(round(FPS * length)):
                t = n / FPS
                i = max([0] + [j for j, c in enumerate(cues) if c["start"] <= t])
                phase = t - cues[i]["start"]
                key = (
                    i,
                    n if phase < 1.23 and i in (0, 4, 10, 11, 12, 16) else n // 12,
                )
                if key != last:
                    page.evaluate("t=>seek(t)", t)
                    photo = page.screenshot(type="jpeg", quality=97)
                    last = key
                proc.stdin.write(photo)
        finally:
            proc.stdin.close()
            browser.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")
    print("Seconds", length)


if __name__ == "__main__":
    main()
