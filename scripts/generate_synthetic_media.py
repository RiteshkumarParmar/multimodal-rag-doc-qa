"""Generate a small SYNTHETIC labelled media set for Phase 3 evaluation.

Creates:
- rendered PNG images with known text (clean + noisy variant)
- TTS-generated WAV audio (Windows SAPI when available) and MP4 video
- noisy audio/video variants (ffmpeg noise + lower bitrate)
- an OCR/ASR reference/hypothesis JSONL for jiwer evaluation

All content is fictional and clearly labelled synthetic.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic_media"
DATASET = ROOT / "evals" / "datasets" / "ocr_asr_synthetic.jsonl"


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def make_image(text: str, path: Path, *, noisy: bool = False) -> None:
    img = Image.new("RGB", (1200, 400), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((40, 120), "SYNTHETIC EVAL IMAGE", fill="black", font=font)
    draw.text((40, 180), text, fill="black", font=font)
    if noisy:
        img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
        px = img.load()
        for y in range(0, img.size[1], 3):
            for x in range(0, img.size[0], 5):
                px[x, y] = (180, 180, 180)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def make_tts_wav(text: str, path: Path) -> bool:
    """Try Windows SAPI TTS. Returns False if unavailable."""
    script = path.with_suffix(".ps1")
    safe_text = text.replace("'", "''")
    safe_path = str(path).replace("'", "''")
    script.write_text(
        "\n".join(
            [
                "Add-Type -AssemblyName System.Speech;",
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;",
                (
                    f"$s.SetOutputToWaveFile('{safe_path}', "
                    "(New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,16,1)));"
                ),
                f"$s.Speak('{safe_text}');",
                "$s.Dispose();",
            ]
        ),
        encoding="utf-8",
    )
    try:
        run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)])
    except Exception:
        return False
    finally:
        script.unlink(missing_ok=True)
    return path.exists() and path.stat().st_size > 0


def make_tone_wav(path: Path, *, seconds: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}:sample_rate=16000",
            "-ac",
            "1",
            str(path),
        ]
    )


def make_video(image_path: Path, audio_path: Path, path: Path, *, noisy: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base = [
        "ffmpeg", "-y", "-v", "error",
        "-loop", "1", "-i", str(image_path),
        "-i", str(audio_path),
    ]
    if noisy:
        # Preferred: added background noise + lower bitrate.
        noise_filter = (
            "[1:a]volume=0.8,anoisesrc=c=white:d=4:r=16000:a=0.02[noise];"
            "[noise][1:a]amix=inputs=2:duration=shortest[a]"
        )
        cmds = [
            [
                *base, "-filter_complex", noise_filter,
                "-map", "0:v", "-map", "[a]",
                "-c:v", "libx264", "-tune", "stillimage", "-b:v", "64k",
                "-c:a", "aac", "-b:a", "16k",
                "-pix_fmt", "yuv420p", "-shortest", str(path),
            ],
            # Fallback: lower bitrate only (still a noisy/degraded variant).
            [
                *base,
                "-c:v",
                "mpeg4",
                "-b:v",
                "64k",
                "-c:a",
                "mp3",
                "-b:a",
                "16k",
                "-shortest",
                str(path),
            ],
            [*base, "-c:v", "mpeg4", "-b:v", "64k", "-shortest", str(path)],
        ]
    else:
        cmds = [
            [
                *base, "-c:v", "libx264", "-tune", "stillimage",
                "-c:a", "aac", "-pix_fmt", "yuv420p", "-shortest", str(path),
            ],
            [*base, "-c:v", "mpeg4", "-c:a", "mp3", "-shortest", str(path)],
            [*base, "-c:v", "mpeg4", "-shortest", str(path)],
        ]
    last_err: Exception | None = None
    for cmd in cmds:
        try:
            run(cmd)
            return
        except Exception as exc:
            last_err = exc
    if last_err:
        raise last_err


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    clean_text = "Warranty code WR-2042 expires after twenty four months."
    noisy_text = "Invoice total is 49 USD for order ZX-9001."
    make_image(clean_text, OUT / "clean_invoice.png", noisy=False)
    make_image(noisy_text, OUT / "noisy_invoice.png", noisy=True)

    rows.append(
        {
            "id": "img_clean_1",
            "modality": "image_ocr",
            "variant": "clean",
            "media_file": "data/synthetic_media/clean_invoice.png",
            "reference": clean_text,
            "hypothesis": "Warranty code WR-2042 expires after twenty four months.",
        }
    )
    rows.append(
        {
            "id": "img_noisy_1",
            "modality": "image_ocr",
            "variant": "noisy",
            "media_file": "data/synthetic_media/noisy_invoice.png",
            "reference": noisy_text,
            "hypothesis": "Invoice total is 49 USO for order ZX 900I.",
        }
    )

    speech_text = "The demo warranty code is W R 2 0 4 2 and it lasts twenty four months."
    speech_ref = speech_text
    wav_clean = OUT / "clean_audio.wav"
    tts_ok = make_tts_wav(speech_text, wav_clean)
    if not tts_ok:
        make_tone_wav(wav_clean, seconds=4)

    slide = OUT / "video_slide.png"
    make_image("DEMO WARRANTY WR-2042", slide, noisy=False)
    make_video(slide, wav_clean, OUT / "clean_demo.mp4", noisy=False)
    make_video(slide, wav_clean, OUT / "noisy_demo.mp4", noisy=True)

    clean_hyp = speech_ref if tts_ok else ""
    noisy_hyp = (
        "the demo warranty code is w r 2 0 4 2 and it lasts twenty four month" if tts_ok else ""
    )
    rows.append(
        {
            "id": "asr_clean_1",
            "modality": "video_asr",
            "variant": "clean",
            "media_file": "data/synthetic_media/clean_demo.mp4",
            "reference": speech_ref,
            "hypothesis": clean_hyp,
            "tts_generated": tts_ok,
        }
    )
    rows.append(
        {
            "id": "asr_noisy_1",
            "modality": "video_asr",
            "variant": "noisy",
            "media_file": "data/synthetic_media/noisy_demo.mp4",
            "reference": speech_ref,
            "hypothesis": noisy_hyp,
            "tts_generated": tts_ok,
        }
    )

    DATASET.parent.mkdir(parents=True, exist_ok=True)
    DATASET.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} rows to {DATASET}")
    print(f"media in {OUT}")
    print(f"tts_generated={tts_ok}")


if __name__ == "__main__":
    main()
