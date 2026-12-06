"""Streamlit client for the evidence-grounded Q&A API."""

from __future__ import annotations

import io
import os
import time

import httpx
import streamlit as st

API_URL = os.environ.get("DOCQA_API_URL", "http://localhost:8000")
TIMEOUT = 180.0

st.set_page_config(page_title="Evidence-Grounded Document Q&A", page_icon="📄")


def api_client() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=TIMEOUT)


def ensure_session() -> None:
    if st.session_state.get("token"):
        return
    try:
        with api_client() as client:
            response = client.post("/sessions")
            response.raise_for_status()
            body = response.json()
    except Exception as exc:
        st.error(f"Could not create a session: {type(exc).__name__}")
        st.stop()
    st.session_state.token = body["session_token"]
    st.session_state.workspace = body["workspace_id"]
    st.session_state.messages = []


def headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {st.session_state.token}"}


def fetch_files() -> list[dict]:
    with api_client() as client:
        response = client.get("/files", headers=headers())
        if response.status_code != 200:
            return []
        return response.json().get("files", [])


def fetch_file_content(file_id: str) -> bytes | None:
    with api_client() as client:
        response = client.get(f"/files/{file_id}/content", headers=headers())
        if response.status_code != 200:
            return None
        return response.content


def upload(file) -> None:  # type: ignore[no-untyped-def]
    with api_client() as client:
        response = client.post(
            "/files",
            headers=headers(),
            files={"file": (file.name, file.getvalue(), file.type or "application/octet-stream")},
        )
    if response.status_code == 202:
        st.success(f"Uploaded {file.name}")
    else:
        st.error(f"Upload rejected: {response.json().get('message', response.text)}")


def delete_file(file_id: str) -> None:
    with api_client() as client:
        response = client.delete(f"/files/{file_id}", headers=headers())
    if response.status_code == 204:
        st.success("File deleted")
        st.rerun()
    else:
        st.error(response.json().get("message", "Could not delete the file."))


def ask(question: str, file_ids: list[str]) -> dict | None:
    payload: dict = {"question": question}
    if file_ids:
        payload["file_ids"] = file_ids
    with api_client() as client:
        response = client.post("/ask", headers=headers(), json=payload)
    if response.status_code != 200:
        st.error(response.json().get("message", "The request failed."))
        return None
    return response.json()


def _render_image_citation(citation: dict) -> None:
    content = fetch_file_content(citation["file_id"])
    if not content:
        st.caption("Original image preview unavailable.")
        return
    try:
        from PIL import Image, ImageDraw

        image = Image.open(io.BytesIO(content)).convert("RGB")
        bbox = citation.get("bbox")
        if bbox and len(bbox) == 4:
            draw = ImageDraw.Draw(image)
            x1, y1, x2, y2 = [float(v) for v in bbox]
            # Expand slightly for visibility.
            draw.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline="red", width=3)
        st.image(image, caption="Cited image region (highlighted)", use_container_width=True)
    except Exception:
        st.image(content, caption="Cited image", use_container_width=True)


def _render_video_citation(citation: dict) -> None:
    content = fetch_file_content(citation["file_id"])
    if not content:
        st.caption("Original video preview unavailable.")
        return
    start_s = citation.get("start_s") or citation.get("frame_ts") or 0
    try:
        start_s = int(float(start_s))
    except (TypeError, ValueError):
        start_s = 0
    st.video(content, start_time=start_s)
    label = citation.get("label") or citation.get("location", "")
    st.caption(f"Seek target: {label} (starts at {start_s}s)")


def render_answer(body: dict) -> None:
    st.markdown(body["answer"])
    if body.get("insufficient_evidence"):
        st.info(f"Abstained: {body.get('abstention_reason') or 'insufficient evidence'}")
    if body.get("low_confidence_sources"):
        st.warning(
            "Some cited sources have low OCR/ASR confidence (the transcript or OCR text "
            "may be unclear). Verify the original."
        )
    if body.get("degraded"):
        st.caption("Degraded: " + ", ".join(body["degraded"]))
    for citation in body.get("citations", []):
        title = citation.get("label") or f"{citation['file_name']} - {citation['location']}"
        with st.expander(title):
            st.write(citation.get("excerpt") or "")
            st.caption(
                f"chunk {citation['chunk_id']} | low confidence: {citation['low_confidence']}"
            )
            file_type = citation.get("file_type")
            if file_type == "image":
                _render_image_citation(citation)
            elif file_type == "video":
                _render_video_citation(citation)
    st.caption(f"request {body.get('request_id')} | {body.get('latency_ms')} ms")


ensure_session()

st.title("Evidence-Grounded Document Q&A")
st.caption(
    "Answers come only from uploaded files. Synthetic/fictional demo data is labelled. "
    f"Workspace: `{st.session_state.workspace}`"
)

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader(
        "Upload PDF, DOCX, image or video",
        type=["pdf", "docx", "png", "jpg", "jpeg", "mp4", "mov", "webm"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Ingest files"):
        for file in uploaded:
            upload(file)
    if st.button("Refresh status"):
        st.rerun()
    files = fetch_files()
    if files:
        for record in files:
            icon = {
                "ready": "[ready]",
                "failed": "[failed]",
                "processing": "[processing]",
                "pending": "[pending]",
            }.get(record["status"], "[?]")
            name_col, action_col = st.columns([4, 1])
            with name_col:
                st.write(f"{icon} {record['file_name']} - {record['status']}")
                if record.get("error"):
                    st.caption(record["error"])
            with action_col:
                if st.button("Delete", key=f"delete-{record['file_id']}"):
                    delete_file(record["file_id"])
    else:
        st.write("No files yet.")
    ready_files = [record for record in files if record["status"] == "ready"]
    selected_ids = st.multiselect(
        "Limit to files (optional)",
        options=[record["file_id"] for record in ready_files],
        format_func=lambda file_id: next(
            record["file_name"] for record in ready_files if record["file_id"] == file_id
        ),
    )
    st.divider()
    if st.button("New session"):
        st.session_state.clear()
        st.rerun()

for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_answer(message["body"])
        else:
            st.markdown(message["content"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching evidence..."):
            body = ask(question, selected_ids)
        if body:
            st.session_state.messages.append({"role": "assistant", "body": body})
            render_answer(body)
    time.sleep(0.05)
