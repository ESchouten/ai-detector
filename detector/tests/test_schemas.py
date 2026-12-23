import json
from pathlib import Path

import pydantic
import pytest
from jsonschema import Draft202012Validator, ValidationError

from aidetector.cli import initial_config
from aidetector.configuration.settings import Config
from aidetector.schema import schemas
from tests.support.settings import watching

ROOT = Path(__file__).resolve().parents[2]


def presets(folder: str) -> list[Path]:
    """The whole ones: a mode, `<preset>.<mode>.json`, holds only what it changes."""
    return [
        path
        for path in sorted((ROOT / "config" / folder).glob("*.json"))
        if "." not in path.stem
    ]


def test_schema_validates_offline_template():
    schema = schemas()["config.schema.json"]
    Draft202012Validator.check_schema(schema)
    document = initial_config()
    Draft202012Validator(schema).validate(document)
    Config.model_validate(document)


@pytest.mark.parametrize(
    "path",
    presets("detector"),
    ids=lambda path: path.stem,
)
def test_detector_presets_satisfy_the_canonical_contract_after_binding(path):
    preset = json.loads(path.read_text(encoding="utf-8"))
    exporters = dict(preset.get("exporters", {}))
    if "telegram" in exporters:
        # Whom to alert is chosen in the application; a preset sets the rest.
        exporters["telegram"] = exporters["telegram"] | {"recipient": "farmer"}
    document = watching("0", **preset | {"exporters": exporters})
    document["recipients"] = {"farmer": {"token": "token", "chat": "chat"}}
    Draft202012Validator(schemas()["config.schema.json"]).validate(document)
    Config.model_validate(document)


@pytest.mark.parametrize(
    "path",
    presets("identity"),
    ids=lambda path: path.stem,
)
def test_identity_presets_say_themselves_which_pictures_are_kept(path):
    preset = json.loads(path.read_text(encoding="utf-8"))
    document = watching("0", **preset["detector"])
    document["individuals"] = preset["individuals"]
    Draft202012Validator(schemas()["config.schema.json"]).validate(document)
    individuals = Config.model_validate(document).individuals["cow"]
    # Nothing is left to what the detector would take by itself.
    pictures = individuals.pictures
    assert pictures.model_dump(exclude_unset=True) == pictures.model_dump()


@pytest.mark.parametrize(
    "broken",
    [
        {"cameras": {"barn": {"source": ""}}},
        {"cameras": {"barn": {"source": " "}}},
        {"cameras": {"barn": {"source": None}}},
        {"cameras": {"barn": {"source": "0"}, "Yard": {"source": "1"}}},
        {"detectors": {"detector-1": {"cameras": {}}}},
        {"detectors": {}},
        {"ai_connections": {"gemini": {"model": []}}},
        {"alarm": {"topic": "not a topic"}},
    ],
)
def test_schema_and_runtime_reject_the_same_settings(broken):
    document = watching("0") | broken
    with pytest.raises(ValidationError):
        Draft202012Validator(schemas()["config.schema.json"]).validate(document)
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate(document)


@pytest.mark.parametrize(
    "directory",
    [
        "",
        " ",
        ".",
        "..",
        "/absolute",
        "nested/category",
        r"nested\category",
        "C:category",
    ],
)
def test_schema_rejects_disk_paths_that_break_archive_discovery(directory):
    validator = Draft202012Validator(schemas()["config.schema.json"])
    with pytest.raises(ValidationError):
        validator.validate(
            watching("video.mp4", exporters={"disk": {"directory": directory}})
        )


def test_contract_describes_real_event_metadata_and_accepts_existing_records():
    schema = schemas()["contract.schema.json"]
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema | {"required": []})
    recording = {
        "timestamp": "2026-01-01T12-00-00",
        "validated": True,
        "confidence": 0.9,
        "confidences": {"cow": 0.9},
        "detections": 3,
        "start": "2026-01-01T12:00:00",
        "end": "2026-01-01T12:00:01",
        "duration": 1,
        "crop": {"x1": 10, "y1": 10, "x2": 40, "y2": 40},
    }
    validator.validate({"recording": recording})
    with pytest.raises(ValidationError):
        validator.validate({"recording": {"unrelated_provider_metadata": "value"}})


def test_committed_schemas_match_their_authoritative_python_models():
    for filename, schema in schemas().items():
        assert json.loads((ROOT / "config" / filename).read_text()) == schema
