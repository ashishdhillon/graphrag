# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for community report graph context builder."""

import pandas as pd

import graphrag.data_model.schemas as schemas
from graphrag.index.operations.summarize_communities.graph_context.context_builder import (
    _prepare_reports_at_level,
)


class _DummyTokenizer:
    """Minimal tokenizer for unit testing context string assembly."""

    def num_tokens(self, text: str) -> int:
        return len(text.split())


def _sample_nodes_and_edges() -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.DataFrame([
        {
            schemas.TITLE: "ALICE",
            schemas.COMMUNITY_ID: 0,
            schemas.COMMUNITY_LEVEL: 0,
            schemas.NODE_DEGREE: 1,
            schemas.NODE_DETAILS: {
                schemas.SHORT_ID: 1,
                schemas.TITLE: "ALICE",
                schemas.DESCRIPTION: "Engineer",
                schemas.NODE_DEGREE: 1,
            },
        },
        {
            schemas.TITLE: "BOB",
            schemas.COMMUNITY_ID: 0,
            schemas.COMMUNITY_LEVEL: 0,
            schemas.NODE_DEGREE: 1,
            schemas.NODE_DETAILS: {
                schemas.SHORT_ID: 2,
                schemas.TITLE: "BOB",
                schemas.DESCRIPTION: "Manager",
                schemas.NODE_DEGREE: 1,
            },
        },
    ])
    edges = pd.DataFrame([
        {
            schemas.SHORT_ID: 10,
            schemas.EDGE_SOURCE: "ALICE",
            schemas.EDGE_TARGET: "BOB",
            schemas.DESCRIPTION: "works with",
            schemas.EDGE_DEGREE: 2,
        }
    ])
    return nodes, edges


def test_prepare_reports_at_level_includes_grouped_claims():
    """Claims must be grouped into lists per entity so sort_context renders -----Claims-----."""
    nodes, edges = _sample_nodes_and_edges()
    claims = pd.DataFrame([
        {
            schemas.CLAIM_SUBJECT: "ALICE",
            schemas.CLAIM_DETAILS: {
                schemas.SHORT_ID: 101,
                schemas.CLAIM_SUBJECT: "ALICE",
                schemas.TYPE: "EMPLOYMENT",
                schemas.CLAIM_STATUS: "TRUE",
                schemas.DESCRIPTION: "Alice leads security",
            },
        },
        {
            schemas.CLAIM_SUBJECT: "ALICE",
            schemas.CLAIM_DETAILS: {
                schemas.SHORT_ID: 102,
                schemas.CLAIM_SUBJECT: "ALICE",
                schemas.TYPE: "ACHIEVEMENT",
                schemas.CLAIM_STATUS: "TRUE",
                schemas.DESCRIPTION: "Alice authored RFC-42",
            },
        },
    ])

    result = _prepare_reports_at_level(
        node_df=nodes,
        edge_df=edges,
        claim_df=claims,
        tokenizer=_DummyTokenizer(),  # type: ignore[arg-type]
        level=0,
        max_context_tokens=4000,
    )

    assert len(result) == 1
    ctx = result.iloc[0][schemas.CONTEXT_STRING]
    assert "-----Claims-----" in ctx
    assert "Alice leads security" in ctx
    assert "Alice authored RFC-42" in ctx
    # Multiple claims on ALICE must not duplicate the ALICE entity row
    assert len(result.iloc[0][schemas.ALL_CONTEXT]) == 2


def test_prepare_reports_at_level_handles_empty_claims_df():
    """An empty claim DataFrame should not fail or emit a Claims section."""
    nodes, edges = _sample_nodes_and_edges()
    empty_claims = pd.DataFrame(
        columns=[schemas.CLAIM_SUBJECT, schemas.CLAIM_DETAILS]
    )

    result = _prepare_reports_at_level(
        node_df=nodes,
        edge_df=edges,
        claim_df=empty_claims,
        tokenizer=_DummyTokenizer(),  # type: ignore[arg-type]
        level=0,
        max_context_tokens=4000,
    )

    assert len(result) == 1
    ctx = result.iloc[0][schemas.CONTEXT_STRING]
    assert "-----Claims-----" not in ctx
    assert "ALICE" in ctx
