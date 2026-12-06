
"""Tests for structure-aware ingestion configuration."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.ingestion.config import StructureProcessingConfig


def test_default_configuration():

    config = StructureProcessingConfig()

    assert config.margin_ratio == 0.08
    assert config.large_font_ratio == 1.25
    assert config.bold_threshold == 0.80

    assert config.table_coverage_threshold == 0.80
    assert config.prose_coverage_threshold == 0.10

    assert config.max_horizontal_gap_ratio == 1.50
    assert config.minimum_vertical_overlap == 0.85

    assert config.merge_threshold == 80.0
    assert config.rejection_threshold == 45.0

    assert config.minimum_evidence_coverage == 80.0


def test_custom_configuration():

    config = StructureProcessingConfig(
        merge_threshold=90.0,
        rejection_threshold=40.0,
        margin_ratio=0.06
    )

    assert config.merge_threshold == 90.0
    assert config.rejection_threshold == 40.0
    assert config.margin_ratio == 0.06


def test_configuration_is_immutable():

    config = StructureProcessingConfig()

    with pytest.raises(FrozenInstanceError):
        config.merge_threshold = 95.0


def test_configuration_replacement():

    original = StructureProcessingConfig()

    modified = replace(
        original,
        merge_threshold=90.0
    )

    assert original.merge_threshold == 80.0
    assert modified.merge_threshold == 90.0

    assert original is not modified


@pytest.mark.parametrize(
    "field_name, invalid_value",
    [
        ("margin_ratio", -0.1),
        ("margin_ratio", 0.5),
        ("bold_threshold", 1.5),
        ("minimum_vertical_overlap", -0.2),
        ("alignment_tolerance", 1.2),
        ("table_coverage_threshold", 1.1),
        ("prose_coverage_threshold", -0.1),
        ("table_region_padding", -2.0),
        ("max_horizontal_gap_ratio", -1.0),
        ("max_gap_font_ratio", -0.5),
        ("max_vertical_center_ratio", -0.1),
        ("max_heading_characters", 0),
        ("max_heading_characters", 10.5),
        ("large_font_ratio", 0.9),
        ("bold_font_ratio", 0.5),
        ("merge_threshold", 110.0),
        ("rejection_threshold", -10.0),
        ("minimum_evidence_coverage", 150.0),
        ("minimum_evidence_coverage", -5.0),
        ("margin_ratio", float("nan")),
        ("max_horizontal_gap_ratio", float("inf")),
    ]
)
def test_invalid_configuration_values(
    field_name,
    invalid_value
):

    with pytest.raises(ValueError):

        StructureProcessingConfig(
            **{field_name: invalid_value}
        )


def test_invalid_table_threshold_order():

    with pytest.raises(ValueError):

        StructureProcessingConfig(
            prose_coverage_threshold=0.9,
            table_coverage_threshold=0.8
        )


def test_equal_table_thresholds():

    with pytest.raises(ValueError):

        StructureProcessingConfig(
            prose_coverage_threshold=0.8,
            table_coverage_threshold=0.8
        )


def test_invalid_geometry_threshold_order():

    with pytest.raises(ValueError):

        StructureProcessingConfig(
            top_threshold=0.9,
            bottom_threshold=0.8
        )


def test_invalid_decision_threshold_order():

    with pytest.raises(ValueError):

        StructureProcessingConfig(
            rejection_threshold=85.0,
            merge_threshold=80.0
        )


def test_equal_decision_thresholds():

    with pytest.raises(ValueError):

        StructureProcessingConfig(
            rejection_threshold=80.0,
            merge_threshold=80.0
        )
