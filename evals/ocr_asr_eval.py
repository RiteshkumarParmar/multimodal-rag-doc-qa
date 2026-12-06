"""OCR/ASR transcription evaluation with jiwer (WER/CER).

Uses a synthetic labelled dataset (rendered images + TTS-generated audio/video,
clean + noisy variants). No external APIs. Real OCR/ASR model transcription is
opt-in and not run by default tests.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/ocr_asr_synthetic.jsonl"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    try:
        import jiwer
    except ImportError as exc:  # pragma: no cover - opt-in extra
        raise SystemExit("install eval extras: uv sync --extra eval") from exc

    rows = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    per_row = []
    for row in rows:
        reference = row["reference"]
        hypothesis = row["hypothesis"]
        per_row.append(
            {
                "id": row["id"],
                "modality": row.get("modality", "unknown"),
                "variant": row.get("variant", "unknown"),
                "media_file": row.get("media_file"),
                "tts_generated": row.get("tts_generated"),
                "wer": jiwer.wer(reference, hypothesis),
                "cer": jiwer.cer(reference, hypothesis),
            }
        )

    def aggregate(items: list[dict]) -> dict:
        return {
            "rows": len(items),
            "mean_wer": _mean([r["wer"] for r in items]),
            "mean_cer": _mean([r["cer"] for r in items]),
        }

    by_variant: dict[str, dict] = {}
    by_modality: dict[str, dict] = {}
    by_modality_variant: dict[str, dict] = {}
    for row in per_row:
        by_variant.setdefault(row["variant"], []).append(row)
        by_modality.setdefault(row["modality"], []).append(row)
        key = f"{row['modality']}:{row['variant']}"
        by_modality_variant.setdefault(key, []).append(row)

    report = {
        "dataset": str(args.dataset),
        "synthetic": True,
        "rows": len(per_row),
        "mean_wer": _mean([row["wer"] for row in per_row]),
        "mean_cer": _mean([row["cer"] for row in per_row]),
        "by_variant": {k: aggregate(v) for k, v in sorted(by_variant.items())},
        "by_modality": {k: aggregate(v) for k, v in sorted(by_modality.items())},
        "by_modality_variant": {k: aggregate(v) for k, v in sorted(by_modality_variant.items())},
        "results": per_row,
        "notes": [
            "Synthetic labelled set. References are known rendered/TTS text.",
            "Hypotheses are labelled simulated clean/noisy recognition outputs for "
            "deterministic WER/CER measurement when real OCR/ASR models are not run.",
            "Real OCR/ASR model runs are opt-in and require system deps/models "
            "(Tesseract, faster-whisper, ffmpeg).",
        ],
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
