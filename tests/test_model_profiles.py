
import pytest

from src.embeddings.model_profiles import (
    get_model_profile,
    create_embedding_config
)


def test_default_profile_is_e5():

    profile = get_model_profile()

    assert profile.profile_name == "e5"

    assert profile.model_name == (
        "intfloat/e5-base-v2"
    )

    assert profile.embedding_dimension == 768


@pytest.mark.parametrize(
    "name,model_name,revision",
    [
        (
            "mpnet",
            "sentence-transformers/all-mpnet-base-v2",
            "e8c3b32edf5434bc2275fc9bab85f82640a19130"
        ),
        (
            "e5",
            "intfloat/e5-base-v2",
            "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
        )
    ]
)
def test_model_revision_pairing(
    name,
    model_name,
    revision
):

    config = create_embedding_config(name)

    assert config.model_name == model_name

    assert config.model_revision == revision


def test_execution_settings():

    config = create_embedding_config(
        "e5",
        batch_size=32,
        device="cpu",
        local_files_only=True
    )

    assert config.batch_size == 32

    assert config.device == "cpu"

    assert config.local_files_only


def test_unsupported_profile():

    with pytest.raises(ValueError):

        get_model_profile("unknown-model")
