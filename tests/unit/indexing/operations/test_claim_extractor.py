# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for ClaimExtractor gleaning and empty-response parsing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from graphrag.index.operations.extract_covariates.claim_extractor import (
    ClaimExtractor,
)


def _mock_model(responses: list[str]) -> SimpleNamespace:
    iterator = iter(responses)

    async def completion_async(messages):
        return SimpleNamespace(content=next(iterator))

    return SimpleNamespace(completion_async=AsyncMock(side_effect=completion_async))


@pytest.mark.asyncio
async def test_claim_extractor_retains_gleaning_claims() -> None:
    model = _mock_model([
        "(COMPANY A<|>GOVERNMENT<|>REGULATION<|>TRUE<|>2026-01-01<|>2026-02-01<|>desc1<|>src1)<|COMPLETE|>",
        "(COMPANY B<|>AGENCY<|>AUDIT<|>FALSE<|>2026-03-01<|>2026-04-01<|>desc2<|>src2)<|COMPLETE|>",
    ])
    extractor = ClaimExtractor(
        model=model,
        extraction_prompt="{input_text} {claim_description} {entity_specs}",
        max_gleanings=1,
    )

    result = await extractor(
        texts=["doc text"],
        entity_spec="organization",
        resolved_entities={},
        claim_description="claims",
    )

    assert len(result.output) == 2
    assert [c["subject_id"] for c in result.output] == ["COMPANY A", "COMPANY B"]


@pytest.mark.asyncio
async def test_claim_extractor_complete_only_returns_empty_list() -> None:
    model = _mock_model(["<|COMPLETE|>"])
    extractor = ClaimExtractor(
        model=model,
        extraction_prompt="{input_text} {claim_description} {entity_specs}",
        max_gleanings=0,
    )

    result = await extractor(
        texts=["doc text"],
        entity_spec="organization",
        resolved_entities={},
        claim_description="claims",
    )

    assert result.output == []


@pytest.mark.asyncio
async def test_claim_extractor_skips_empty_gleaning_response() -> None:
    model = _mock_model([
        "(COMPANY A<|>GOVERNMENT<|>REGULATION<|>TRUE<|>NONE<|>NONE<|>desc1<|>src1)<|COMPLETE|>",
        "<|COMPLETE|>",
    ])
    extractor = ClaimExtractor(
        model=model,
        extraction_prompt="{input_text} {claim_description} {entity_specs}",
        max_gleanings=1,
    )

    result = await extractor(
        texts=["doc text"],
        entity_spec="organization",
        resolved_entities={},
        claim_description="claims",
    )

    assert len(result.output) == 1
    assert result.output[0]["subject_id"] == "COMPANY A"
