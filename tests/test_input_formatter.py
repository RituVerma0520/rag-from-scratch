
import pytest

from src.embeddings.model_profiles import (
    get_model_profile
)

from src.embeddings.input_formatter import (
    format_query,
    format_passage,
    format_embedding_input,
    format_embedding_inputs
)


def test_e5_query_prefix():

    assert format_query(
        "What is calcium?"
    ) == "query: What is calcium?"


def test_e5_passage_prefix():

    assert format_passage(
        "Calcium supports bones."
    ) == "passage: Calcium supports bones."


@pytest.mark.parametrize(
    "formatter",
    [
        format_query,
        format_passage
    ]
)
def test_mpnet_has_no_prefix(formatter):

    assert formatter(
        "Calcium",
        profile_name="mpnet"
    ) == "Calcium"


def test_formatting_preserves_text():

    text = "Section: Minerals\n\nCalcium "

    assert format_passage(
        text
    ) == "passage: " + text


def test_batch_formatting():

    profile = get_model_profile("e5")

    result = format_embedding_inputs(

        ["Iron", "Calcium"],

        input_role="passage",

        profile=profile
    )

    assert result == [
        "passage: Iron",
        "passage: Calcium"
    ]


def test_invalid_role():

    with pytest.raises(ValueError):

        format_embedding_input(

            "Calcium",

            input_role="unknown",

            profile=get_model_profile("e5")
        )


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n"]
)
def test_empty_input(text):

    with pytest.raises(ValueError):

        format_query(text)


def test_non_string_input():

    with pytest.raises(TypeError):

        format_passage(123)
