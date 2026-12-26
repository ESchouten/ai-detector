"""Which models can be had, and which can go to free space."""

from pathlib import Path

import httpx
import pytest

from aidetector.server.models import Models, folder_of
from aidetector.server.problems import Problem
from aidetector.server.settings.model import new_settings, read
from aidetector.server.settings.presets import Presets

IDENTITIES = Presets(Path("none"), preview=True).identities
LINK = "https://models.example/yolo26l.onnx"


@pytest.fixture
def models(tmp_path, outside):
    return Models(tmp_path / "models", outside.client())


def there(models, name, file="model.onnx"):
    (models.directory / name).mkdir(parents=True)
    (models.directory / name / file).write_bytes(b"m")


@pytest.mark.anyio
async def test_a_model_can_be_had_when_it_is_published_or_here_already(models, outside):
    outside.replies["models.example"] = lambda request: httpx.Response(404)
    assert not await models.can_be_had([LINK])
    with pytest.raises(Problem, match="model_unavailable"):
        await models.need(["yolo26l.pt", LINK])
    there(models, folder_of(LINK), "yolo26l.onnx")
    await models.need([LINK])
    # Only the detector can tell whether it has one of another kind of name.
    assert await models.can_be_had(["yolo26l.pt", "models/own/model.onnx"])

    def without_internet(request):
        raise httpx.ConnectError("no route")

    outside.replies["models.example"] = without_internet
    assert await models.can_be_had([LINK])
    assert not await models.can_be_had(["https://models.example/other.onnx"])


@pytest.mark.anyio
async def test_a_model_is_here_once_all_of_it_was_downloaded(models, outside):
    file = models.directory / folder_of(LINK) / "yolo26l.onnx"

    async def cut_off():
        yield b"half of "
        raise httpx.ReadError("the line went down")

    outside.replies["models.example"] = lambda _: httpx.Response(200, content=cut_off())
    assert not await models.download([LINK])
    assert list(file.parent.iterdir()) == []
    outside.replies["models.example"] = lambda _: httpx.Response(200, content=b"model")
    assert await models.download(["yolo26l.pt", LINK])
    assert file.read_bytes() == b"model"
    assert await models.download([LINK])
    assert len(outside.to("models.example")) == 2


def settings_with(model):
    """That recognise cows, and have a detector with this model."""
    identity = IDENTITIES.get("cow")
    used = identity.individuals.model_dump(mode="json", exclude_unset=True)
    yolo = {"model": model, "confidence": 0.5, "tracking": True, "task": "segment"}
    return identity.individuals.pictures.model, read(
        {
            "cameras": {"barn": {"source": "rtsp://camera/1"}},
            "detectors": {"cows": {"cameras": {"barn": {}}, "yolo": yolo}},
            "individuals": {identity.kind: used},
        }
    )


def test_models_that_the_settings_use_stay_and_so_does_what_is_not_ours(models):
    pictures, settings = settings_with(LINK)
    used = {folder_of(LINK), folder_of(pictures)}
    old = folder_of("https://models.example/old.onnx")
    for folder in (*used, old, "prepared/abc", "own", "notes"):
        there(models, folder)
    (models.directory / "yolo26l.pt").write_bytes(b"m")
    models.clear(settings)
    left = {path.name for path in models.directory.iterdir()}
    assert left == {*used, "own", "notes", "yolo26l.pt"}


def test_a_downloaded_model_that_the_settings_name_by_its_file_stays(models):
    folder = folder_of("https://models.example/first.onnx")
    there(models, folder)
    _, settings = settings_with(f"models/{folder}/model.onnx")
    models.clear(settings)
    assert (models.directory / folder / "model.onnx").exists()


def test_there_is_nothing_to_clear_before_the_first_model(models):
    models.clear(new_settings())
    assert not models.directory.exists()
