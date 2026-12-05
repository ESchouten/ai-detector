import numpy as np
import pytest

from aidetector.adapters.individuals.embedding import EmbeddingModel
from tests.support.onnx_model import write_embedding_model

# BGR pictures of one colour each, of different sizes.
RED = np.full((40, 60, 3), (0, 0, 255), np.uint8)
GREEN = np.full((90, 30, 3), (0, 255, 0), np.uint8)


def test_a_model_that_takes_any_size_gets_square_pictures_and_gives_their_first_token(
    tmp_path,
):
    fixed = str(tmp_path / "fixed.onnx")
    free = str(tmp_path / "free.onnx")
    write_embedding_model(fixed)
    write_embedding_model(free, size=None)

    model = EmbeddingModel(free, "key", 224, processor=True)

    # Its embeddings are kept apart from those of another size.
    assert (model.key, model.providers) == ("key-224", ("CPUExecutionProvider",))
    vectors = model.embed([RED, GREEN])
    assert vectors.shape == (2, 3)
    same = EmbeddingModel(fixed, "key").embed([RED, GREEN])
    assert np.allclose(vectors, same, atol=1e-4)


def test_a_model_that_takes_any_size_has_to_be_told_which(tmp_path):
    free = str(tmp_path / "free.onnx")
    write_embedding_model(free, size=None)

    with pytest.raises(ValueError, match="any size"):
        EmbeddingModel(free, "key", processor=True)
