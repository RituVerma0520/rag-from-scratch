
"""Configuration for structure-aware PDF ingestion."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class StructureProcessingConfig:
    """Thresholds controlling structure-aware document processing."""

    # Page margin detection
    margin_ratio: float = 0.08

    # Structural heading detection
    large_font_ratio: float = 1.25
    bold_font_ratio: float = 1.10
    bold_threshold: float = 0.80
    max_heading_characters: int = 120

    # Table and prose separation
    table_region_padding: float = 2.0
    table_coverage_threshold: float = 0.80
    prose_coverage_threshold: float = 0.10

    # Visual line consolidation
    max_vertical_center_ratio: float = 0.15
    minimum_vertical_overlap: float = 0.85
    max_horizontal_gap_ratio: float = 1.50
    visual_line_font_difference_ratio: float = 0.10

    # Physical paragraph reconstruction
    max_gap_font_ratio: float = 0.70
    max_indent_font_ratio: float = 0.50
    max_font_difference_ratio: float = 0.10

    # Cross-page continuation geometry
    bottom_threshold: float = 0.85
    top_threshold: float = 0.20
    alignment_tolerance: float = 0.03

    # Cross-page continuation decisions
    merge_threshold: float = 80.0
    rejection_threshold: float = 45.0
    minimum_evidence_coverage: float = 80.0

    def __post_init__(self) -> None:
        """Validate configuration immediately after initialization."""

        self._validate_ratios()
        self._validate_nonnegative_values()
        self._validate_heading_thresholds()
        self._validate_table_thresholds()
        self._validate_geometry_thresholds()
        self._validate_decision_thresholds()

    def _validate_ratios(self) -> None:

        ratio_fields = (
            "margin_ratio",
            "bold_threshold",
            "table_coverage_threshold",
            "prose_coverage_threshold",
            "minimum_vertical_overlap",
            "visual_line_font_difference_ratio",
            "max_font_difference_ratio",
            "bottom_threshold",
            "top_threshold",
            "alignment_tolerance",
        )

        for field_name in ratio_fields:

            value = getattr(self, field_name)

            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"{field_name} must be between 0 and 1"
                )

    def _validate_nonnegative_values(self) -> None:

        fields = (
            "table_region_padding",
            "max_vertical_center_ratio",
            "max_horizontal_gap_ratio",
            "max_gap_font_ratio",
            "max_indent_font_ratio",
        )

        for field_name in fields:

            value = getattr(self, field_name)

            if not isfinite(value) or value < 0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative"
                )

    def _validate_heading_thresholds(self) -> None:

        if (
            not isfinite(self.large_font_ratio)
            or self.large_font_ratio <= 1
        ):
            raise ValueError(
                "large_font_ratio must be greater than 1"
            )

        if (
            not isfinite(self.bold_font_ratio)
            or self.bold_font_ratio <= 1
        ):
            raise ValueError(
                "bold_font_ratio must be greater than 1"
            )

        if (
            type(self.max_heading_characters) is not int
            or self.max_heading_characters <= 0
        ):
            raise ValueError(
                "max_heading_characters must be a positive integer"
            )

    def _validate_table_thresholds(self) -> None:

        if (
            self.prose_coverage_threshold
            >= self.table_coverage_threshold
        ):
            raise ValueError(
                "Prose coverage threshold must be lower "
                "than table coverage threshold"
            )

    def _validate_geometry_thresholds(self) -> None:

        if not 0 <= self.margin_ratio < 0.5:
            raise ValueError(
                "margin_ratio must be less than 0.5"
            )

        if self.top_threshold >= self.bottom_threshold:
            raise ValueError(
                "Top threshold must be lower than bottom threshold"
            )

    def _validate_decision_thresholds(self) -> None:

        if not (
            0 <= self.rejection_threshold
            < self.merge_threshold <= 100
        ):
            raise ValueError(
                "Invalid continuation decision thresholds"
            )

        if not 0 <= self.minimum_evidence_coverage <= 100:
            raise ValueError(
                "Minimum evidence coverage must be between 0 and 100"
            )
