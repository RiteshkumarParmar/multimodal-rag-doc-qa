"""Video parsing: ffmpeg audio extraction, faster-whisper ASR, sampled-frame OCR.

Audio transcription and frame OCR run concurrently. Frames can be sampled on a
fixed interval or by scene change. Near-identical consecutive frames are
deduplicated before OCR.
"""

from __future__ import annotations

import asyncio
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import IngestionError
from app.core.schemas import FileType
from app.ingestion.parsers.base import ParsedUnit
from app.ingestion.parsers.image import extract_ocr_regions


@dataclass
class _FrameCandidate:
    path: Path
    timestamp: float


def _run(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)


def _probe_duration(path: Path) -> float | None:
    try:
        result = _run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def _extract_audio(video_path: Path, output: Path) -> None:
    try:
        _run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(output),
            ],
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise IngestionError("audio extraction failed") from exc
    if not output.exists() or output.stat().st_size == 0:
        raise IngestionError("audio extraction produced no audio")


def _dhash(image, size: int = 8) -> int:  # type: ignore[no-untyped-def]
    # Difference hash for near-duplicate frame detection.
    from PIL import ImageOps

    gray = ImageOps.grayscale(image).resize((size + 1, size))
    pixels = list(gray.getdata())
    bits = 0
    for row in range(size):
        offset = row * (size + 1)
        for col in range(size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _transcribe_audio(audio_path: Path, *, whisper_model: str) -> list[ParsedUnit]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise IngestionError("faster-whisper is not installed") from exc
    try:
        model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(str(audio_path), vad_filter=True)
    except Exception as exc:
        raise IngestionError("speech transcription failed") from exc

    raw: list[dict[str, object]] = []
    for segment in segments:
        text = str(segment.text).strip()
        if not text:
            continue
        confidence = min(1.0, max(0.0, math.exp(float(segment.avg_logprob))))
        raw.append(
            {
                "text": text,
                "start_s": float(segment.start),
                "end_s": float(segment.end),
                "asr_confidence": confidence,
            }
        )
    return _chunk_transcript_segments(raw)


def _chunk_transcript_segments(
    segments: list[dict[str, object]],
    *,
    max_window_s: float = 45.0,
    max_chars: int = 800,
) -> list[ParsedUnit]:
    """Group ASR segments into time/topic windows for stable retrieval."""
    units: list[ParsedUnit] = []
    bucket: list[dict[str, object]] = []
    bucket_chars = 0

    def flush() -> None:
        nonlocal bucket, bucket_chars
        if not bucket:
            return
        text = " ".join(str(s["text"]).strip() for s in bucket).strip()
        if text:
            confs = [
                float(s["asr_confidence"])
                for s in bucket
                if s.get("asr_confidence") is not None
            ]  # type: ignore[arg-type]
            units.append(
                ParsedUnit(
                    text=text,
                    start_s=float(bucket[0]["start_s"]),  # type: ignore[arg-type]
                    end_s=float(bucket[-1]["end_s"]),  # type: ignore[arg-type]
                    asr_confidence=(sum(confs) / len(confs)) if confs else None,
                )
            )
        bucket = []
        bucket_chars = 0

    for seg in segments:
        text = str(seg["text"]).strip()
        if not text:
            continue
        if bucket:
            window = float(seg["end_s"]) - float(bucket[0]["start_s"])  # type: ignore[arg-type]
            if window > max_window_s or (bucket_chars + len(text) > max_chars):
                flush()
        bucket.append(seg)
        bucket_chars += len(text)
    flush()
    return units


def _sample_frame_candidates(
    video_path: Path,
    tmp: Path,
    *,
    duration: float,
    interval_s: int,
    mode: str,
    scene_threshold: float,
) -> list[_FrameCandidate]:
    candidates: list[_FrameCandidate] = []
    if mode == "scene":
        # Extract scene-change frames with timestamps. Fallback to interval on failure.
        pattern = tmp / "scene_%05d.png"
        try:
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(video_path),
                    "-vf",
                    f"select='gt(scene,{scene_threshold})',showinfo",
                    "-vsync",
                    "vfr",
                    str(pattern),
                ],
                timeout=300,
            )
            # We don't parse showinfo timestamps reliably across ffmpeg builds;
            # pair extracted frames with interval-spaced timestamps as a stable fallback.
            frames = sorted(tmp.glob("scene_*.png"))
            if frames:
                # Spread timestamps proportionally over duration.
                for i, frame_path in enumerate(frames):
                    ts = min(duration, (i * interval_s))
                    candidates.append(_FrameCandidate(path=frame_path, timestamp=ts))
                return candidates
        except (OSError, subprocess.SubprocessError):
            candidates = []

    # Interval sampling (default / fallback).
    timestamp = 0.0
    index = 0
    while timestamp < duration:
        frame_path = tmp / f"frame_{index}.png"
        try:
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{timestamp:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    str(frame_path),
                ],
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            break
        if frame_path.exists():
            candidates.append(_FrameCandidate(path=frame_path, timestamp=timestamp))
        index += 1
        timestamp += interval_s
    return candidates


def _ocr_frames(
    candidates: list[_FrameCandidate],
    *,
    duration: float,
    interval_s: int,
) -> list[ParsedUnit]:
    try:
        from PIL import Image
    except ImportError:
        return []

    units: list[ParsedUnit] = []
    last_hash: int | None = None
    for candidate in candidates:
        try:
            with Image.open(candidate.path) as image:
                rgb = image.convert("RGB")
                frame_hash = _dhash(rgb)
                # Deduplicate near-identical consecutive frames.
                if last_hash is not None and _hamming(frame_hash, last_hash) <= 5:
                    continue
                last_hash = frame_hash
                regions = extract_ocr_regions(rgb)
        except Exception:
            continue
        if not regions:
            continue
        # Combine regions on the frame into one searchable unit (frame-level citation).
        text = " ".join(region.text for region in regions).strip()
        if not text:
            continue
        confs = [r.confidence for r in regions if r.confidence is not None]
        # Use first region bbox as a coarse highlight; UI can show full frame too.
        bbox = regions[0].bbox if len(regions) == 1 else None
        units.append(
            ParsedUnit(
                text=text,
                start_s=candidate.timestamp,
                end_s=min(duration, candidate.timestamp + interval_s),
                frame_ts=candidate.timestamp,
                bbox=bbox,
                ocr_confidence=(sum(confs) / len(confs)) if confs else None,
            )
        )
    return units


class VideoParser:
    file_type = FileType.VIDEO

    def __init__(
        self,
        *,
        frame_interval_s: int = 60,
        frame_mode: str = "interval",
        scene_threshold: float = 0.35,
        max_seconds: int = 900,
        whisper_model: str = "base",
    ) -> None:
        self._frame_interval_s = frame_interval_s
        self._frame_mode = frame_mode
        self._scene_threshold = scene_threshold
        self._max_seconds = max_seconds
        self._whisper_model = whisper_model

    def parse(self, path: Path, *, file_name: str) -> list[ParsedUnit]:
        # Sync wrapper (pipeline calls via to_thread). Internal work is threaded.
        return asyncio.run(self.parse_async(path, file_name=file_name))

    async def parse_async(self, path: Path, *, file_name: str) -> list[ParsedUnit]:
        duration = await asyncio.to_thread(_probe_duration, path)
        if duration and duration > self._max_seconds:
            raise IngestionError("video exceeds the configured duration limit")

        with tempfile.TemporaryDirectory(prefix="docqa-video-") as tmp:
            tmp_path = Path(tmp)
            audio_path = tmp_path / "audio.wav"
            await asyncio.to_thread(_extract_audio, path, audio_path)

            # Run ASR and frame OCR concurrently.
            asr_task = asyncio.to_thread(
                _transcribe_audio, audio_path, whisper_model=self._whisper_model
            )
            frames_task = asyncio.to_thread(
                self._extract_frames, path, tmp_path, duration
            )
            asr_units, frame_units = await asyncio.gather(asr_task, frames_task)

        units = [*asr_units, *frame_units]
        if not units:
            raise IngestionError("video contains no extractable transcript or text")
        return units

    def _extract_frames(
        self, video_path: Path, tmp: Path, duration: float | None
    ) -> list[ParsedUnit]:
        if not duration or duration <= 0:
            return []
        candidates = _sample_frame_candidates(
            video_path,
            tmp,
            duration=duration,
            interval_s=max(1, self._frame_interval_s),
            mode=self._frame_mode,
            scene_threshold=self._scene_threshold,
        )
        return _ocr_frames(candidates, duration=duration, interval_s=max(1, self._frame_interval_s))
