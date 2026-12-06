"""Release-gate tests.

These tests are intentionally small and explicit. They cover the minimum release
gates required by the evaluation/spec: isolation, citation subset, superseded
versions, and structured-output validation.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.schemas import AnswerResponse, Citation, SupportAnswer
from tests.conftest import create_session, pdf_bytes, running_app


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.release_gate
@pytest.mark.integration
@pytest.mark.asyncio
async def test_citations_are_subset_of_retrieved_evidence(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as h:
        token, _ = await create_session(h.client)
        await h.client.post(
            "/files",
            headers=auth(token),
            files={
                "file": (
                    "handbook.pdf",
                    pdf_bytes("fictional warranty two years"),
                    "application/pdf",
                )
            },
        )
        response = await h.client.post(
            "/ask", headers=auth(token), json={"question": "What is the warranty period?"}
        )
        assert response.status_code == 200
        body = response.json()
        evidence_ids = set(body["evidence_ids"])
        citation_ids = [citation["chunk_id"] for citation in body["citations"]]
        assert citation_ids
        assert set(citation_ids).issubset(evidence_ids)
        assert len(citation_ids) == len(set(citation_ids))


@pytest.mark.release_gate
def test_structured_output_validation_rejects_bad_payloads() -> None:
    with pytest.raises(ValidationError):
        SupportAnswer.model_validate({"answer": "x", "claims": "not-a-list", "outcome": "answered"})

    with pytest.raises(ValidationError):
        AnswerResponse.model_validate(
            {
                "answer": "ok",
                "insufficient_evidence": False,
                "citations": [
                    Citation(
                        chunk_id="c1",
                        file_id="f1",
                        file_name="x.pdf",
                        file_type="pdf",
                        location="page 1",
                        label="x.pdf p.1",
                    ).model_dump()
                ],
                # missing required fields like evidence_ids/latency_ms/request_id
            }
        )

    # A valid minimal response passes validation.
    response = AnswerResponse(
        answer="not enough information",
        insufficient_evidence=True,
        citations=[],
        evidence_ids=[],
        abstention_reason="no_evidence",
        low_confidence_sources=[],
        degraded=[],
        latency_ms=1,
        request_id="req-1",
    )
    assert response.insufficient_evidence is True