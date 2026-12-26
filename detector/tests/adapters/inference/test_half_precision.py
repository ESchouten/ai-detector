import numpy as np
import onnx
from onnx import TensorProto

from aidetector.adapters.embedding import EmbeddingModel
from aidetector.adapters.inference.half_precision import half_precision
from tests.support.onnx_model import write_embedding_model


def test_a_model_in_half_precision_is_made_once_and_sees_the_same(tmp_path, prepared):
    path = str(tmp_path / "model.onnx")
    write_embedding_model(path, metadata={"letterbox": "127"})

    half = half_precision(path, prepared)

    assert half != path
    assert half_precision(path, prepared) == half
    casts = [node for node in onnx.load(half).graph.node if node.op_type == "Cast"]
    assert TensorProto.FLOAT16 in {cast.attribute[0].i for cast in casts}
    pictures = [np.full((40, 60, 3), colour, np.uint8) for colour in np.eye(3) * 255]
    vectors = EmbeddingModel(half, "key").embed(pictures)
    assert vectors.dtype == np.float32
    assert np.allclose(vectors, EmbeddingModel(path, "key").embed(pictures), atol=1e-3)


def test_a_model_that_cannot_be_halved_is_used_as_it_is(tmp_path, prepared, caplog):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"not a model")

    assert half_precision(str(path), prepared) == str(path)
    assert "Helper convert exited with status 1" in caplog.text
