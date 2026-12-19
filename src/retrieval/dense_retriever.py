
"""Exact dense retrieval with parent-child aggregation."""

from copy import deepcopy

import torch

from src.embeddings.model_loader import (
    EmbeddingModelBundle
)

from src.embeddings.retrieval_encoder import (
    encode_retrieval_queries
)

from src.embeddings.embedding_validator import (
    validate_embedding_matrix
)

from src.embeddings.embedding_identity import (
    calculate_embedding_fingerprint,
    calculate_text_fingerprint
)

from src.embeddings.input_formatter import (
    format_embedding_input
)

from src.embeddings.model_profiles import (
    get_model_profile
)


DENSE_RETRIEVAL_VERSION = "1.0.0"


def calculate_dense_scores(
    query_embeddings: torch.Tensor,
    document_embeddings: torch.Tensor
) -> torch.Tensor:
    """Calculate dot-product scores for normalized embeddings."""

    if query_embeddings.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional query matrix"
        )

    if document_embeddings.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional document matrix"
        )

    if (
        query_embeddings.shape[1]
        != document_embeddings.shape[1]
    ):

        raise ValueError(
            "Query and document dimensions differ"
        )

    if query_embeddings.dtype != document_embeddings.dtype:

        raise ValueError(
            "Query and document dtypes differ"
        )

    if query_embeddings.device != document_embeddings.device:

        raise ValueError(
            "Query and document devices differ"
        )

    if not torch.isfinite(query_embeddings).all().item():

        raise ValueError(
            "Query embeddings contain nonfinite values"
        )

    if not torch.isfinite(document_embeddings).all().item():

        raise ValueError(
            "Document embeddings contain nonfinite values"
        )

    scores = (
        query_embeddings
        @ document_embeddings.T
    )

    return scores


def aggregate_parent_scores(
    unit_scores: torch.Tensor,
    units: list[dict],
    parent_chunks: list[dict]
) -> torch.Tensor:
    """Aggregate searchable unit scores into canonical parent scores."""

    if unit_scores.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional score matrix"
        )

    if unit_scores.shape[1] != len(units):

        raise ValueError(
            "Score columns and retrieval units differ"
        )

    parent_positions = {

        chunk["chunk_id"]: index

        for index, chunk in enumerate(parent_chunks)
    }

    if len(parent_positions) != len(parent_chunks):

        raise ValueError(
            "Duplicate parent chunk IDs"
        )

    parent_scores = torch.full(

        (
            unit_scores.shape[0],
            len(parent_chunks)
        ),

        float("-inf"),

        dtype=unit_scores.dtype,

        device=unit_scores.device
    )

    for unit_index, unit in enumerate(units):

        parent_id = unit["parent_chunk_id"]

        if parent_id not in parent_positions:

            raise ValueError(
                f"Unknown parent chunk: {parent_id}"
            )

        parent_index = parent_positions[parent_id]

        parent_scores[:, parent_index] = (
            torch.maximum(

                parent_scores[:, parent_index],

                unit_scores[:, unit_index]
            )
        )

    if not torch.isfinite(parent_scores).all().item():

        raise ValueError(
            "Parent aggregation produced invalid scores "
            "or some parents have no searchable units"
        )

    return parent_scores


def build_ranked_parent_results(
    unit_scores: torch.Tensor,
    parent_scores: torch.Tensor,
    units: list[dict],
    parent_chunks: list[dict],
    top_k: int = 5,
    max_matched_units: int = 3
) -> list[dict]:
    """Return ranked canonical chunks and matched evidence."""

    if type(top_k) is not int or top_k <= 0:

        raise ValueError(
            "top_k must be a positive integer"
        )

    if (
        type(max_matched_units) is not int
        or max_matched_units <= 0
    ):

        raise ValueError(
            "max_matched_units must be positive"
        )

    if unit_scores.ndim != 1:

        raise ValueError(
            "Expected one query's unit scores"
        )

    if parent_scores.ndim != 1:

        raise ValueError(
            "Expected one query's parent scores"
        )

    if len(unit_scores) != len(units):

        raise ValueError(
            "Unit score count mismatch"
        )

    if len(parent_scores) != len(parent_chunks):

        raise ValueError(
            "Parent score count mismatch"
        )

    unit_positions_by_parent = {}

    for index, unit in enumerate(units):

        unit_positions_by_parent.setdefault(

            unit["parent_chunk_id"],

            []

        ).append(index)

    ranked_parent_indices = torch.argsort(

        parent_scores,

        descending=True,

        stable=True

    )[:top_k].tolist()

    results = []

    for rank, parent_index in enumerate(

        ranked_parent_indices,

        start=1
    ):

        parent = parent_chunks[parent_index]

        parent_id = parent["chunk_id"]

        candidate_indices = (
            unit_positions_by_parent.get(parent_id, [])
        )

        if not candidate_indices:

            raise ValueError(
                f"Parent has no searchable units: {parent_id}"
            )

        sorted_unit_indices = sorted(

            candidate_indices,

            key=lambda index: (
                -unit_scores[index].item(),
                index
            )
        )

        matched_units = []

        for index in sorted_unit_indices[:max_matched_units]:

            unit = units[index]

            matched_units.append({

                "unit_id": unit["unit_id"],

                "unit_type": unit["unit_type"],

                "row_id": unit.get("row_id"),

                "entity": unit.get("entity"),

                "score": unit_scores[index].item(),

                "text": unit["text"],

                "pages": list(unit["pages"]),

                "source_cell_ids": list(
                    unit.get("source_cell_ids", [])
                ),

                "source_segments": deepcopy(
                    unit.get("source_segments", [])
                ),

                "needs_review": unit.get(
                    "needs_review", False
                )
            })

        results.append({

            "rank": rank,

            "chunk_id": parent_id,

            "chunk_index": parent["chunk_index"],

            "document_id": parent["document_id"],

            "chunk_type": parent["chunk_type"],

            "score": parent_scores[parent_index].item(),

            "section_heading": parent.get(
                "section_heading"
            ),

            "category": parent.get("category"),

            "table_id": parent.get("table_id"),

            "text": parent["text"],

            "pages": list(parent["page_numbers"]),

            "page_bboxes": deepcopy(
                parent.get("page_bboxes", [])
            ),

            "source_segments": deepcopy(
                parent.get("source_segments", [])
            ),

            "best_unit": deepcopy(matched_units[0]),

            "matched_units": matched_units,

            "needs_review": (
                parent.get("needs_review", False)
                or any(
                    unit["needs_review"]
                    for unit in matched_units
                )
            )
        })

    return results


class DenseRetriever:
    """Reusable exact dense retriever with canonical parent recovery."""

    def __init__(
        self,
        dataset: dict,
        representation: dict,
        embedding_result: dict,
        bundle: EmbeddingModelBundle,
        profile_name: str = "e5"
    ):

        self.bundle = bundle

        self.profile_name = profile_name

        self.profile = get_model_profile(profile_name)

        self.parent_chunks = deepcopy(
            dataset["chunks"]
        )

        self.units = deepcopy(
            representation["units"]
        )

        self.vector_records = deepcopy(
            embedding_result["vector_records"]
        )

        self.document_embeddings = (
            embedding_result["embeddings"]
            .detach()
            .cpu()
            .clone()
        )

        self.embedding_identity = deepcopy(
            embedding_result["embedding_identity"]
        )

        self.embedding_fingerprint = (
            embedding_result["embedding_fingerprint"]
        )

        self.representation_fingerprint = (
            embedding_result["representation_fingerprint"]
        )

        self.document_id = dataset["document_id"]

        self._validate_collection(
            dataset,
            representation,
            embedding_result
        )


    def _validate_collection(
        self,
        dataset,
        representation,
        embedding_result
    ):

        if dataset.get("validation", {}).get("passed") is not True:

            raise ValueError(
                "Canonical dataset validation failed"
            )

        if representation.get("validation", {}).get("passed") is not True:

            raise ValueError(
                "Retrieval representation validation failed"
            )

        if embedding_result.get("validation", {}).get("passed") is not True:

            raise ValueError(
                "Document embedding validation failed"
            )

        if not self.parent_chunks or not self.units:

            raise ValueError(
                "Cannot retrieve from an empty collection"
            )

        if (
            representation["document_id"]
            != self.document_id

            or embedding_result["document_id"]
            != self.document_id
        ):

            raise ValueError(
                "Document identity mismatch"
            )

        if (
            representation["representation_fingerprint"]
            != self.representation_fingerprint
        ):

            raise ValueError(
                "Representation fingerprint mismatch"
            )

        if (
            calculate_embedding_fingerprint(
                self.embedding_identity
            )
            != self.embedding_fingerprint
        ):

            raise ValueError(
                "Invalid embedding fingerprint"
            )

        if self.embedding_identity.get(
            "normalize_embeddings"
        ) is not True:

            raise ValueError(
                "Dense retrieval requires normalized embeddings"
            )

        if len(self.units) != len(self.vector_records):

            raise ValueError(
                "Unit and vector record counts differ"
            )

        validation = validate_embedding_matrix(

            self.document_embeddings,

            expected_count=len(self.units),

            expected_dimension=(
                self.profile.embedding_dimension
            ),

            require_normalized=True
        )

        if not validation["passed"]:

            raise ValueError(
                f"Invalid document embeddings: "
                f"{validation['errors']}"
            )

        parent_ids = {
            chunk["chunk_id"]
            for chunk in self.parent_chunks
        }

        if len(parent_ids) != len(self.parent_chunks):

            raise ValueError(
                "Duplicate parent identities"
            )

        represented_parents = {
            unit["parent_chunk_id"]
            for unit in self.units
        }

        if represented_parents != parent_ids:

            raise ValueError(
                "Parent coverage mismatch"
            )

        seen_unit_ids = set()

        for index, (unit, record) in enumerate(
            zip(self.units, self.vector_records)
        ):

            if unit["unit_id"] in seen_unit_ids:

                raise ValueError(
                    "Duplicate searchable unit ID"
                )

            seen_unit_ids.add(unit["unit_id"])

            if (
                unit["unit_index"] != index

                or record["vector_index"] != index

                or record["unit_id"] != unit["unit_id"]

                or record["parent_chunk_id"]
                != unit["parent_chunk_id"]
            ):

                raise ValueError(
                    f"Vector mapping mismatch at index {index}"
                )

            formatted_text = format_embedding_input(

                unit["embedding_text"],

                input_role="passage",

                profile=self.profile
            )

            expected_hash = calculate_text_fingerprint(
                formatted_text
            )

            if (
                record["formatted_text_sha256"]
                != expected_hash
            ):

                raise ValueError(
                    f"Stale embedding detected: "
                    f"{unit['unit_id']}"
                )


    def score_queries(
        self,
        queries: list[str]
    ) -> dict:
        """Encode queries and calculate unit and parent scores."""

        if not queries:

            raise ValueError(
                "At least one query is required"
            )

        query_result = encode_retrieval_queries(

            queries,

            self.bundle,

            profile_name=self.profile_name,

            expected_fingerprint=(
                self.embedding_fingerprint
            )
        )

        query_embeddings = query_result["embeddings"]

        unit_scores = calculate_dense_scores(

            query_embeddings,

            self.document_embeddings
        )

        parent_scores = aggregate_parent_scores(

            unit_scores,

            self.units,

            self.parent_chunks
        )

        return {

            "queries": list(queries),

            "query_embeddings": query_embeddings,

            "unit_scores": unit_scores,

            "parent_scores": parent_scores
        }


    def search_batch(
        self,
        queries: list[str],
        top_k: int = 5,
        max_matched_units: int = 3
    ) -> list[dict]:
        """Retrieve ranked parent chunks for multiple queries."""

        if type(top_k) is not int or top_k <= 0:

            raise ValueError(
                "top_k must be a positive integer"
            )

        if (
            type(max_matched_units) is not int
            or max_matched_units <= 0
        ):

            raise ValueError(
                "max_matched_units must be positive"
            )

        scored = self.score_queries(queries)

        output = []

        for query_index, query in enumerate(queries):

            results = build_ranked_parent_results(

                scored["unit_scores"][query_index],

                scored["parent_scores"][query_index],

                self.units,

                self.parent_chunks,

                top_k=top_k,

                max_matched_units=max_matched_units
            )

            output.append({

                "query": query,

                "retrieval_version": (
                    DENSE_RETRIEVAL_VERSION
                ),

                "retrieval_strategy": (
                    "exact_dense_max_child"
                ),

                "embedding_fingerprint": (
                    self.embedding_fingerprint
                ),

                "representation_fingerprint": (
                    self.representation_fingerprint
                ),

                "requested_top_k": top_k,

                "returned_count": len(results),

                "results": results
            })

        return output


    def search(
        self,
        query: str,
        top_k: int = 5,
        max_matched_units: int = 3
    ) -> dict:
        """Retrieve ranked canonical chunks for a single query."""

        return self.search_batch(

            [query],

            top_k=top_k,

            max_matched_units=max_matched_units

        )[0]

