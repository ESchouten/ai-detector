import numpy as np
import pytest

from aidetector.adapters.embedding import EmbeddingModel, processor_session
from tests.support.onnx_model import write_embedding_model, write_event_model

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


def test_a_model_trained_on_letterboxed_pictures_sees_them_whole_on_its_grey(
    tmp_path,
):
    stretched = str(tmp_path / "stretched.onnx")
    boxed = str(tmp_path / "boxed.onnx")
    plain = {"mean": "0,0,0", "std": "1,1,1"}
    write_embedding_model(stretched, metadata=plain)
    write_embedding_model(boxed, metadata=plain | {"letterbox": "114"})

    # Stretched, a red picture is all red; letterboxed, a third is grey.
    square = np.full((60, 60, 3), 114, np.uint8)
    square[10:50] = RED
    letterboxed = EmbeddingModel(boxed, "key").embed([RED])
    model = EmbeddingModel(stretched, "key")
    assert np.allclose(letterboxed, model.embed([square]), atol=0.02)
    assert not np.allclose(letterboxed, model.embed([RED]), atol=0.1)


def test_accelerator_failure_falls_back_to_unwrapped_processor_session(
    tmp_path, monkeypatch, caplog
):
    import logging

    import onnxruntime as ort

    fixed = str(tmp_path / "fixed.onnx")
    write_embedding_model(fixed)
    original = ort.InferenceSession
    calls = []

    def broken_wrapper(path, sess_options=None, providers=None, **kwargs):
        calls.append(("wrapper", providers))
        raise RuntimeError("CoreML unsupported op")

    broken_wrapper.__wrapped__ = lambda path, **kwargs: (
        calls.append(("unwrapped", kwargs.get("providers"))),
        original(path, **kwargs),
    )[1]
    monkeypatch.setattr(ort, "InferenceSession", broken_wrapper)

    caplog.set_level(logging.WARNING)
    model = EmbeddingModel(fixed, "abc123")
    assert model.providers == ("CPUExecutionProvider",)
    assert calls == [
        ("wrapper", None),
        ("unwrapped", ["CPUExecutionProvider"]),
    ]
    assert "falling back to the processor" in caplog.text

    monkeypatch.setattr(ort, "InferenceSession", original)
    with pytest.raises(RuntimeError, match="Could not open missing.onnx"):
        EmbeddingModel(str(tmp_path / "missing.onnx"), "missing")


def test_a_model_with_an_open_batch_runs_on_core_ml_one_picture_at_a_time(
    tmp_path, monkeypatch, caplog
):
    import logging

    import onnxruntime as ort

    path = str(tmp_path / "model.onnx")
    write_embedding_model(path)
    expected = EmbeddingModel(path, "key", processor=True).embed([RED, GREEN, RED])
    original = ort.InferenceSession

    # Like Core ML, which cannot build a model whose batch is left open.
    def core_ml(path, sess_options=None, **kwargs):
        session = original(
            path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        if not isinstance(session.get_inputs()[0].shape[0], int):
            raise RuntimeError("Failed to create MLModel")
        return session

    monkeypatch.setattr(ort, "InferenceSession", core_ml)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    caplog.set_level(logging.WARNING)
    vectors = EmbeddingModel(path, "key").embed([RED, GREEN, RED])
    assert "falling back" not in caplog.text
    assert np.allclose(vectors, expected, atol=1e-6)


def test_a_picture_the_model_gives_no_direction_is_like_nothing(tmp_path, caplog):
    path = str(tmp_path / "model.onnx")
    write_embedding_model(path, metadata={"mean": "0,0,0", "std": "1,1,1"})

    # All black, its colour means are nought: a vector without a direction.
    black = np.zeros((40, 60, 3), np.uint8)
    vectors = EmbeddingModel(path, "key").embed([RED, black])
    assert np.allclose(vectors[0], [1, 0, 0], atol=1e-6)
    assert (vectors[1] == 0).all()
    assert "Model key gave no usable embedding for 1 of 2 picture(s)" in caplog.text


def test_a_model_that_judges_names_its_classes_and_scores_each_picture(tmp_path):
    path = str(tmp_path / "judge.onnx")
    write_event_model(path, ["calf", "mounting"], margin=0.2)

    model = EmbeddingModel(path, "key", processor=True)

    assert model.names == ("calf", "mounting")
    assert model.margin == 0.2
    vectors, scores = model.infer([RED, GREEN, RED // 2])
    assert np.allclose(vectors[:2], [[1, 0, 0], [0, 1, 0]])
    assert np.allclose(scores, [[1, 0], [0, 1], [127 / 255, 0]], atol=1e-6)
    assert np.array_equal(model.embed([RED, GREEN]), vectors[:2])


def test_a_model_without_names_only_embeds_with_the_usual_margin(tmp_path):
    path = str(tmp_path / "plain.onnx")
    write_embedding_model(path)

    model = EmbeddingModel(path, "key", processor=True)

    assert model.names == ()
    assert model.margin == 0.35
    assert model.infer([RED])[1] is None


@pytest.mark.parametrize(
    "names,settings,message",
    [
        (["calf"], {"outputs": ("embedding", "probabilities")}, "embedding and scores"),
        (["calf"], {"outputs": ("features", "scores")}, "embedding and scores"),
        # Logits or percentages would read as always or never sure.
        (["calf"], {"scale": -1}, "one probability per name"),
        (["calf"], {"scale": 100}, "one probability per name"),
        (["calf", "calf"], {}, "distinct classes"),
        ([], {}, "distinct classes"),
        ("calf", {}, "distinct classes"),
        (["calf"], {"margin": -0.1}, "cannot be negative"),
    ],
)
def test_a_judging_model_that_breaks_its_contract_is_refused_when_opened(
    tmp_path, names, settings, message
):
    path = str(tmp_path / "judge.onnx")
    write_event_model(path, names, **settings)

    with pytest.raises(ValueError, match=message):
        EmbeddingModel(path, "key", processor=True)


def test_processor_session_disables_cpu_arena_and_mem_pattern(tmp_path):
    path = str(tmp_path / "fixed.onnx")
    write_embedding_model(path)
    session = processor_session(path)
    options = session.get_session_options()
    assert options.enable_cpu_mem_arena is False
    assert options.enable_mem_pattern is False
    assert options.inter_op_num_threads == 1
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert options.get_session_config_entry("session.inter_op.allow_spinning") == "0"


def test_lut_pixel_normalisation_matches_float_arithmetic(tmp_path):
    path = str(tmp_path / "fixed.onnx")
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    write_embedding_model(
        path,
        metadata={
            "mean": ",".join(map(str, mean)),
            "std": ",".join(map(str, std)),
        },
    )
    model = EmbeddingModel(path, "key", processor=True)
    # Every byte value 0..255 across all three BGR channels.
    ramp = np.arange(256, dtype=np.uint8)
    image = np.stack([ramp, np.roll(ramp, 85), np.roll(ramp, 170)], axis=-1)
    image = np.broadcast_to(image[None, :, :], (224, 256, 3)).copy()
    resized = model._resized(image)
    expected = (
        resized[:, :, ::-1].astype(np.float32) / 255.0 - np.array(mean, np.float32)
    ) / np.array(std, np.float32)
    expected = expected.transpose(2, 0, 1)
    np.testing.assert_allclose(model._pixels(image), expected, atol=1e-6)


def test_embedding_model_uses_session_run_uint8_and_closes_session(tmp_path):
    from types import SimpleNamespace

    calls, closed = [], []

    class CustomSession:
        def get_providers(self):
            return ["TensorRT"]

        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=(1, 3, 16, 16))]

        def get_outputs(self):
            return [SimpleNamespace(name="embedding", shape=(1, 3))]

        def get_modelmeta(self):
            return SimpleNamespace(
                custom_metadata_map={"mean": "0,0,0", "std": "1,1,1"}
            )

        def run_uint8(self, outputs, images, mean, std):
            calls.append((outputs, images.dtype, images.shape))
            # Return RGB channel means.
            return [images[:, :, :, ::-1].mean(axis=(1, 2)).astype(np.float32) / 255.0]

        def close(self):
            closed.append(True)

    model = EmbeddingModel("unused.onnx", "key", session=CustomSession())
    assert model.providers == ("TensorRT",)
    vectors = model.embed([RED, GREEN])
    assert len(calls) == 2
    assert all(
        dtype == np.uint8 and shape == (1, 16, 16, 3) for _, dtype, shape in calls
    )
    np.testing.assert_allclose(vectors, [[1, 0, 0], [0, 1, 0]], atol=1e-6)
    model.close()
    assert closed == [True]
