
import pytest
import torch

from src.retrieval.dense_retriever import (
    calculate_dense_scores,
    aggregate_parent_scores,
    build_ranked_parent_results
)


def test_dense_similarity():

    query = torch.tensor([
        [1.0, 0.0]
    ])

    documents = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0]
    ])

    scores = calculate_dense_scores(
        query,
        documents
    )

    expected = torch.tensor([
        [1.0, 0.0, -1.0]
    ])

    assert torch.allclose(
        scores,
        expected
    )


def test_multiple_query_scores():

    queries = torch.eye(2)

    documents = torch.eye(2)

    scores = calculate_dense_scores(
        queries,
        documents
    )

    assert torch.allclose(
        scores,
        torch.eye(2)
    )


def test_dimension_mismatch():

    with pytest.raises(ValueError):

        calculate_dense_scores(

            torch.ones(1, 3),

            torch.ones(2, 4)
        )


def test_nonfinite_scores_rejected():

    with pytest.raises(ValueError):

        calculate_dense_scores(

            torch.tensor([[float("nan"), 0.0]]),

            torch.ones(1, 2)
        )


def test_maximum_child_aggregation():

    units = [
        {"parent_chunk_id": "A"},
        {"parent_chunk_id": "B"},
        {"parent_chunk_id": "A"},
        {"parent_chunk_id": "C"}
    ]

    parents = [
        {"chunk_id": "A"},
        {"chunk_id": "B"},
        {"chunk_id": "C"}
    ]

    unit_scores = torch.tensor([
        [0.4, 0.7, 0.9, 0.5]
    ])

    scores = aggregate_parent_scores(

        unit_scores,

        units,

        parents
    )

    expected = torch.tensor([
        [0.9, 0.7, 0.5]
    ])

    assert torch.allclose(
        scores,
        expected
    )


def test_negative_child_scores():

    scores = aggregate_parent_scores(

        torch.tensor([
            [-0.4, -0.7]
        ]),

        [
            {"parent_chunk_id": "A"},
            {"parent_chunk_id": "A"}
        ],

        [
            {"chunk_id": "A"}
        ]
    )

    assert torch.allclose(

        scores,

        torch.tensor([[-0.4]])
    )


def test_parent_without_children_rejected():

    with pytest.raises(ValueError):

        aggregate_parent_scores(

            torch.tensor([[0.5]]),

            [
                {"parent_chunk_id": "A"}
            ],

            [
                {"chunk_id": "A"},
                {"chunk_id": "B"}
            ]
        )


def test_unknown_parent_rejected():

    with pytest.raises(ValueError):

        aggregate_parent_scores(

            torch.tensor([[0.5]]),

            [
                {"parent_chunk_id": "unknown"}
            ],

            [
                {"chunk_id": "A"}
            ]
        )


def test_parent_order_alignment():

    scores = aggregate_parent_scores(

        torch.tensor([[0.8, 0.3]]),

        [
            {"parent_chunk_id": "A"},
            {"parent_chunk_id": "B"}
        ],

        [
            {"chunk_id": "B"},
            {"chunk_id": "A"}
        ]
    )

    assert torch.allclose(

        scores,

        torch.tensor([[0.3, 0.8]])
    )


def test_ranked_result_preserves_context():

    parent = {
        "chunk_id": "A",
        "chunk_index": 0,
        "document_id": "test",
        "chunk_type": "table",
        "text": "Complete parent context",
        "page_numbers": [1]
    }

    units = [

        {
            "unit_id": "row_1",
            "unit_type": "table_row",
            "parent_chunk_id": "A",
            "entity": "Calcium",
            "row_id": "r1",
            "text": "Calcium supports bones",
            "pages": [1],
            "source_cell_ids": ["c1"]
        },

        {
            "unit_id": "row_2",
            "unit_type": "table_row",
            "parent_chunk_id": "A",
            "entity": "Sodium",
            "row_id": "r2",
            "text": "Sodium supports fluid balance",
            "pages": [1],
            "source_cell_ids": ["c2"]
        }
    ]

    results = build_ranked_parent_results(

        torch.tensor([0.9, 0.4]),

        torch.tensor([0.9]),

        units,

        [parent],

        top_k=5,

        max_matched_units=1
    )

    assert len(results) == 1

    result = results[0]

    assert result["rank"] == 1

    assert result["chunk_id"] == "A"

    assert result["text"] == (
        "Complete parent context"
    )

    assert result["best_unit"]["entity"] == (
        "Calcium"
    )

    assert result["best_unit"]["source_cell_ids"] == [
        "c1"
    ]

    assert len(result["matched_units"]) == 1
