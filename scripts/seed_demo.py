"""Create a session, upload synthetic files, poll ingestion, and ask one question."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import httpx

from scripts.generate_synthetic_data import generate_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument(
        "--question", default="What is the fictional warranty period?"
    )
    args = parser.parse_args()

    manifest = generate_all(args.data_dir)
    with httpx.Client(base_url=args.api_url, timeout=180) as client:
        session = client.post("/sessions")
        session.raise_for_status()
        token = session.json()["session_token"]
        headers = {"Authorization": f"Bearer {token}"}
        file_ids = []
        for item in manifest["files"]:
            path = args.data_dir / item["name"]
            response = client.post(
                "/files",
                headers=headers,
                files={"file": (path.name, path.read_bytes())},
            )
            response.raise_for_status()
            file_ids.append(response.json()["file_id"])
            print(f"uploaded {path.name}: {response.json()['status']}")

        deadline = time.time() + 120
        while time.time() < deadline:
            statuses = [
                client.get(f"/files/{file_id}", headers=headers).json()["status"]
                for file_id in file_ids
            ]
            if all(status in {"ready", "failed"} for status in statuses):
                break
            time.sleep(2)
        print("ingestion statuses:", statuses)
        if any(status == "failed" for status in statuses):
            raise SystemExit("one or more synthetic files failed ingestion")

        answer = client.post(
            "/ask", headers=headers, json={"question": args.question}
        )
        answer.raise_for_status()
        print(answer.text)


if __name__ == "__main__":
    main()
