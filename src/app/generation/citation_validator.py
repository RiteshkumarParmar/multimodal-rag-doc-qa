"""Citation existence validation. Plain set lookup, no model calls."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CitationValidation(BaseModel):
    valid_ids: list[str] = Field(default_factory=list)
    invalid_ids: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.valid_ids) and not self.invalid_ids


def validate_citations(cited_ids: list[str], evidence_ids: set[str]) -> CitationValidation:
    valid: list[str] = []
    invalid: list[str] = []
    for chunk_id in dict.fromkeys(cited_ids):
        if not isinstance(chunk_id, str) or chunk_id not in evidence_ids:
            invalid.append(str(chunk_id))
        else:
            valid.append(chunk_id)
    return CitationValidation(valid_ids=valid, invalid_ids=invalid)
