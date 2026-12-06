"""Integration tests: full HTTP flow against local Qdrant and fake models."""

from __future__ import annotations

import pytest

from app.core.schemas import WorkspaceScope
from tests.conftest import create_session, pdf_bytes, running_app
from tests.fakes import FakeClaimChecker, FakeLLM, FakeReranker


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def upload(client, token: str, data: bytes | None = None):  # type: ignore[no-untyped-def]
    return await client.post(
        "/files",
        headers=auth(token),
        files={"file": ("handbook.pdf", data or pdf_bytes(), "application/pdf")},
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_end_to_end_upload_ask_citation(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as harness:
        token, workspace = await create_session(harness.client)

        upload_response = await upload(harness.client, token)
        assert upload_response.status_code == 202, upload_response.text
        uploaded = upload_response.json()
        assert uploaded["status"] == "ready"
        assert uploaded["duplicate"] is False

        ask = await harness.client.post(
            "/ask",
            headers=auth(token),
            json={"question": "What is the warranty period?"},
        )
        assert ask.status_code == 200, ask.text
        body = ask.json()
        assert body["insufficient_evidence"] is False
        assert body["answer"].startswith("The fictional warranty period is two years.")
        assert body["citations"]
        citation = body["citations"][0]
        assert citation["file_name"] == "handbook.pdf"
        assert citation["page"] == 3
        assert citation["location"] == "page 3"
        assert citation["chunk_id"] in body["evidence_ids"]
        assert "synthetic-support@example.test" not in (citation["excerpt"] or "")
        assert harness.claim_checker.calls == 1
        assert harness.reranker.calls == 1
        assert body["request_id"]

        # The retrieved evidence IDs are from this workspace only.
        scope = WorkspaceScope(workspace_id=workspace)
        assert await harness.container.store.count_published(scope) >= 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_duplicate_upload_is_idempotent(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as harness:
        token, workspace = await create_session(harness.client)
        first = (await upload(harness.client, token)).json()
        second = (await upload(harness.client, token)).json()
        assert second["file_id"] == first["file_id"]
        assert second["duplicate"] is True
        scope = WorkspaceScope(workspace_id=workspace)
        first_count = await harness.container.store.count_published(scope)
        third = (await upload(harness.client, token)).json()
        assert third["duplicate"] is True
        assert await harness.container.store.count_published(scope) == first_count


@pytest.mark.integration
@pytest.mark.asyncio
async def test_workspaces_cannot_see_each_other(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as harness:
        token_a, _ = await create_session(harness.client)
        token_b, _ = await create_session(harness.client)
        uploaded = (await upload(harness.client, token_a)).json()

        other_get = await harness.client.get(
            f"/files/{uploaded['file_id']}", headers=auth(token_b)
        )
        assert other_get.status_code == 404

        other_ask = await harness.client.post(
            "/ask",
            headers=auth(token_b),
            json={"question": "warranty?", "file_ids": [uploaded["file_id"]]},
        )
        assert other_ask.status_code == 404

        empty_ask = await harness.client.post(
            "/ask", headers=auth(token_b), json={"question": "warranty?"}
        )
        assert empty_ask.status_code == 200
        assert empty_ask.json()["insufficient_evidence"] is True
        assert empty_ask.json()["abstention_reason"] == "no_evidence"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_workspace_id_in_request_body_is_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as harness:
        token, _ = await create_session(harness.client)
        response = await harness.client.post(
            "/ask",
            headers=auth(token),
            json={"question": "warranty?", "workspace_id": "attacker_workspace"},
        )
        assert response.status_code == 422
        assert response.json()["code"] == "invalid_input"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_missing_or_invalid_session_is_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as harness:
        assert (await harness.client.post("/ask", json={"question": "x"})).status_code == 401
        response = await harness.client.post(
            "/ask",
            headers={"Authorization": "Bearer not-a-real-token"},
            json={"question": "warranty?"},
        )
        assert response.status_code == 401


@pytest.mark.integration
@pytest.mark.asyncio
async def test_invalid_upload_is_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as harness:
        token, _ = await create_session(harness.client)
        response = await harness.client.post(
            "/files",
            headers=auth(token),
            files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
        )
        assert response.status_code == 413
        assert response.json()["code"] == "upload_rejected"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_invalid_model_citation_abstains(tmp_path) -> None:  # type: ignore[no-untyped-def]
    llm = FakeLLM(citations=["f" * 40])
    async with running_app(tmp_path, llm=llm) as harness:
        token, _ = await create_session(harness.client)
        await upload(harness.client, token)
        response = await harness.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["insufficient_evidence"] is True
        assert body["abstention_reason"] == "invalid_citation"
        assert body["citations"] == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_llm_failure_returns_explicit_error_not_answer(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path, llm=FakeLLM(fail=True)) as harness:
        token, _ = await create_session(harness.client)
        await upload(harness.client, token)
        response = await harness.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        assert response.status_code == 502
        assert response.json()["code"] == "generation_failed"
        assert "answer" not in response.json()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_reranker_failure_degrades_to_first_stage(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path, reranker=FakeReranker(fail=True)) as harness:
        token, _ = await create_session(harness.client)
        await upload(harness.client, token)
        response = await harness.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        assert response.status_code == 200
        body = response.json()
        assert "reranker_fallback" in body["degraded"]
        assert body["insufficient_evidence"] is False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unsupported_claim_abstains(tmp_path) -> None:  # type: ignore[no-untyped-def]
    checker = FakeClaimChecker(supported=False)
    async with running_app(tmp_path, claim_checker=checker) as harness:
        token, _ = await create_session(harness.client)
        await upload(harness.client, token)
        response = await harness.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        body = response.json()
        assert body["insufficient_evidence"] is True
        assert body["abstention_reason"] == "unsupported_claim"
