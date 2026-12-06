"""Generate the deterministic, clearly labelled fictional PDF/DOCX corpus.

The same corpus definition feeds ``evals/synthetic_corpus.py``, so generated files
and labelled chunk ids cannot drift apart. Every document starts with
``SYNTHETIC FICTIONAL DOCUMENT - not a real company, policy or product.``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from evals.synthetic_corpus import (
    DATASET_VERSION,
    LABEL,
    SEED,
    SyntheticDocument,
    build_corpus,
    content_digest,
)

FIXED_TIMESTAMP = "D:20261205000000Z"


def _fixed_datetime() -> datetime:
    return datetime(2026, 12, 5, tzinfo=UTC)


def generate_pdf(document: SyntheticDocument, path: Path) -> None:
    import fitz

    pdf = fitz.open()
    cover = pdf.new_page()
    cover.insert_text((72, 72), document.title, fontsize=18)
    cover.insert_text((72, 110), LABEL, fontsize=9)
    cover.insert_text(
        (72, 140),
        f"Status: {document.status.value} | Version: {document.version}",
        fontsize=9,
    )
    cover.insert_text((72, 160), f"Corpus reference {document.reference}", fontsize=9)

    for section in document.sections:
        page = pdf.new_page()
        page.insert_text((72, 58), document.title, fontsize=10)
        page.insert_text((72, 74), LABEL, fontsize=7)
        page.insert_text((72, 108), section.heading, fontsize=14)
        overflow = page.insert_textbox(
            fitz.Rect(72, 132, 523, 780),
            section.text,
            fontsize=11,
            lineheight=1.4,
        )
        if overflow < 0:
            raise RuntimeError(f"section does not fit on one page: {document.key}")

    pdf.set_metadata(
        {
            "title": document.title,
            "author": "Synthetic evaluation corpus",
            "subject": LABEL,
            "creator": "doc-qa synthetic generator",
            "producer": "PyMuPDF",
            "creationDate": FIXED_TIMESTAMP,
            "modDate": FIXED_TIMESTAMP,
        }
    )
    pdf.save(path, garbage=4, deflate=True)
    pdf.close()


def generate_docx(document: SyntheticDocument, path: Path) -> None:
    import docx

    document_file = docx.Document()
    document_file.add_heading(document.title, level=1)
    document_file.add_paragraph(LABEL)
    document_file.add_paragraph(
        f"Status: {document.status.value} | Version: {document.version}"
    )
    document_file.add_paragraph(f"Corpus reference {document.reference}")
    for section in document.sections:
        document_file.add_heading(section.heading, level=2)
        document_file.add_paragraph(section.text)

    properties = document_file.core_properties
    properties.title = document.title
    properties.author = "Synthetic evaluation corpus"
    properties.subject = LABEL
    properties.created = _fixed_datetime()
    properties.modified = _fixed_datetime()
    document_file.save(path)


def generate_image(path: Path) -> None:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 40), "SYNTHETIC FICTIONAL LABEL", fill="black")
    draw.text((40, 120), "Model: LUMEN-7", fill="black")
    draw.text((40, 180), "Serial number: FICT-00042", fill="black")
    draw.text((40, 240), "Warranty void if altered.", fill="black")
    image.save(path)


def generate_video(path: Path, frame: Path) -> bool:
    if not shutil.which("ffmpeg"):
        return False
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-i",
        str(frame),
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=8",
        "-t",
        "8",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.returncode == 0 and path.exists()


def _file_entry(document: SyntheticDocument, path: Path) -> dict:
    return {
        "key": document.key,
        "file_id": document.file_id,
        "file_name": document.file_name,
        "file_type": document.file_type.value,
        "status": document.status.value,
        "version": document.version,
        "title": document.title,
        "reference": document.reference,
        "published": document.is_published,
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def generate_all(output: Path, *, include_media: bool = False) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    documents = build_corpus()
    entries: list[dict] = []
    for document in documents:
        path = output / document.file_name
        if document.file_type.value == "pdf":
            generate_pdf(document, path)
        else:
            generate_docx(document, path)
        entries.append(_file_entry(document, path))

    media: list[dict] = []
    if include_media:
        image_path = output / "label_synthetic.png"
        generate_image(image_path)
        media.append({"name": image_path.name, "size_bytes": image_path.stat().st_size})
        video_path = output / "install_video_synthetic.mp4"
        if generate_video(video_path, image_path):
            media.append({"name": video_path.name, "size_bytes": video_path.stat().st_size})

    manifest = {
        "synthetic": True,
        "label": LABEL,
        "seed": SEED,
        "dataset_version": DATASET_VERSION,
        "content_digest": content_digest(documents),
        "document_count": len(entries),
        "published_count": sum(1 for entry in entries if entry["published"]),
        "documents": entries,
        "media": media,
    }
    (output / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument(
        "--include-media",
        action="store_true",
        help="also write one PNG and, when ffmpeg exists, one MP4 demo file",
    )
    args = parser.parse_args()
    manifest = generate_all(args.output, include_media=args.include_media)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
