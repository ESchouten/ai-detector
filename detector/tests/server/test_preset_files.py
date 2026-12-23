"""Preset files: those that come with the server, an installation's own, and
those published for every installation."""

import hashlib
import json

import httpx
import pytest

from aidetector.server.problems import Problem
from aidetector.server.settings.presets import (
    Presets,
    bundled_directory,
    choices,
    downloadable,
    identity_preset,
    published,
)

CONFIG = bundled_directory()


def bundled(tmp_path, *published_presets):
    return Presets(tmp_path / "presets", published=list(published_presets))


def raw(folder: str, id: str) -> dict:
    return json.loads((CONFIG / folder / f"{id}.json").read_text())


def test_bundled_presets_keep_their_models_options_and_recordings_and_say_their_kind(
    tmp_path,
):
    presets = bundled(tmp_path).detectors()
    assert [preset.id for preset in presets] == [
        "calving-catcher",
        "calving-catcher-tailup",
        "calving-catcher.low-power",
        "cow-catcher",
        "general",
    ]
    for preset in presets:
        file = raw("detector", preset.id)
        assert preset.detector["yolo"] == {**preset.detector["yolo"], **file["yolo"]}
        assert preset.detector["exporters"]["disk"] == [file["exporters"]["disk"]]
        assert preset.telegram == file["exporters"].get("telegram")
        if preset.id != "general":
            # Its question waits for an AI connection.
            assert preset.detector["vlm"] == [file["vlm"]]
        # Version 1.0 reads these files too and would refuse one that says so itself.
        assert "kind" not in file
        assert preset.detector.get("kind") == (
            None if preset.id == "general" else "cow"
        )
    assert [(choice.id, choice.modes) for choice in choices(p.id for p in presets)] == [
        ("calving-catcher", ("low-power",)),
        ("calving-catcher-tailup", ()),
        ("cow-catcher", ()),
        ("general", ()),
    ]


def test_the_low_power_mode_differs_only_in_how_often_it_looks_and_how_much_it_needs_to_see(
    tmp_path,
):
    presets = {preset.id: preset for preset in bundled(tmp_path).detectors()}
    usual, low = presets["calving-catcher"], presets["calving-catcher.low-power"]
    assert low.telegram == usual.telegram

    def shared(detector):
        return {
            **detector,
            "detection": {**detector["detection"], "interval": None},
            "yolo": {**detector["yolo"], "frames_min": None},
        }

    assert shared(low.detector) == shared(usual.detector)
    assert (
        usual.detector["detection"]["interval"],
        usual.detector["yolo"]["frames_min"],
    ) == (1, 10)
    assert (
        low.detector["detection"]["interval"],
        low.detector["yolo"]["frames_min"],
    ) == (5, 5)


def test_the_bundled_identities_bring_a_detector_that_follows_and_outlines_and_modes_differ_in_its_model(
    tmp_path,
):
    presets = bundled(tmp_path).identities()
    assert [
        (p.id, p.kind, p.individuals["labels"], p.detector["yolo"]["model"])
        for p in presets
    ] == [
        ("cow.high-power", "cow", ["cow"], "yolo26x-seg.pt"),
        ("cow", "cow", ["cow"], "yolo26l-seg.pt"),
        ("cow.low-power", "cow", ["cow"], "yolo26s-seg.pt"),
    ]

    def settings(preset):
        return preset.individuals, {
            **preset.detector,
            "yolo": {**preset.detector["yolo"], "model": ""},
        }

    cow = presets[1]
    for mode in presets:
        assert settings(mode) == settings(cow)
    # Their reader reads the cameras a person switches it on for.
    assert list(cow.individuals["readers"]) == ["ear-tag"]


def write(folder, name, value):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(value if isinstance(value, str) else json.dumps(value))


def test_an_installations_own_presets_replace_the_bundled_ones_and_changes_count_at_the_next_read(
    tmp_path,
):
    presets = bundled(tmp_path)
    own = tmp_path / "presets"
    write(own, "barn.json", raw("detector", "cow-catcher"))
    write(own, "barn.quiet.json", raw("detector", "general"))
    write(own, "notes.txt", "not a preset")
    assert [preset.id for preset in presets.detectors()] == ["barn", "barn.quiet"]
    assert (
        presets.detector("barn", "quiet").detector["yolo"]
        == presets.detectors()[1].detector["yolo"]
    )
    (own / "barn.quiet.json").unlink()
    write(own, "pen.json", raw("detector", "general"))
    assert [preset.id for preset in presets.detectors()] == ["barn", "pen"]
    with pytest.raises(Problem, match="preset_gone"):
        presets.detector("barn", "quiet")
    # Identities stay the bundled ones while it has none of its own.
    assert "cow" in [preset.id for preset in presets.identities()]


def test_a_presets_telegram_sets_part_of_its_alerts_never_the_recipient(tmp_path):
    own = tmp_path / "presets"
    general = raw("detector", "general")
    write(
        own,
        "calving.json",
        {
            **general,
            "exporters": {**general["exporters"], "telegram": {"alert_every": 3}},
        },
    )
    [preset] = bundled(tmp_path).detectors()
    assert preset.telegram == {"alert_every": 3}
    assert preset.detector["exporters"]["telegram"] == []
    write(
        own,
        "calving.json",
        {**general, "exporters": {"telegram": {"recipient": "someone"}}},
    )
    with pytest.raises(Problem) as refused:
        bundled(tmp_path).detectors()
    assert refused.value.params == {
        "file": "calving.json",
        "detail": "Telegram settings in a preset leave out the recipient",
    }


@pytest.mark.parametrize(
    ("value", "detail"),
    [
        ("{not json", "not valid JSON"),
        ([], "a preset holds a detector"),
        ({"yolo": {"model": 5}}, None),
    ],
)
def test_an_invalid_preset_file_is_named_and_nothing_else_is_taken_in_its_place(
    tmp_path, value, detail
):
    write(tmp_path / "presets", "broken.json", value)
    presets = bundled(tmp_path)
    with pytest.raises(Problem) as refused:
        presets.detectors()
    assert (refused.value.code, refused.value.params["file"]) == (
        "invalid_preset",
        "broken.json",
    )
    if detail:
        assert refused.value.params["detail"] == detail
    assert presets.valid_detectors() == []


def test_a_missing_preset_folder_is_an_error(tmp_path):
    with pytest.raises(Problem, match="unreadable_presets"):
        Presets(tmp_path / "presets", bundled=tmp_path / "nowhere").detectors()


def test_an_identity_preset_holds_individuals_of_one_kind_and_its_detector_follows_and_outlines():
    cow = raw("identity", "cow")
    assert (
        identity_preset("barn.json", {"individuals": cow["individuals"]}).detector
        is None
    )
    refusals = {
        "an identity preset holds": {"individuals": cow["individuals"], "telegram": {}},
        "one kind": {
            "individuals": {
                **cow["individuals"],
                "goat": {**cow["individuals"]["cow"], "labels": ["goat"]},
            }
        },
        "follows and outlines": {
            **cow,
            "detector": {
                **cow["detector"],
                "yolo": {**cow["detector"]["yolo"], "task": "detect"},
            },
        },
    }
    for detail, value in refusals.items():
        with pytest.raises(Problem) as refused:
            identity_preset("barn.json", value)
        assert detail in refused.value.params["detail"]


def github(files: dict, listing=None):
    """A folder on GitHub with these files, and what it asked."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(
                200,
                json=listing
                if listing is not None
                else [
                    {"name": name, "download_url": f"https://raw.example/{name}"}
                    for name in files
                ],
            )
        found = files.get(request.url.path.lstrip("/"))
        return (
            httpx.Response(200, json=found)
            if found is not None
            else httpx.Response(404)
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


@pytest.mark.anyio
async def test_published_presets_come_from_a_folder_listing_without_what_this_version_cannot_use(
    caplog,
):
    newer = {**raw("detector", "general"), "detection": {"interval": 2}}
    client = github(
        {
            "general.json": newer,
            "future.json": {**newer, "yolo": {"model": 5}},
            "README.md": "about the presets",
        }
    )
    found = await published(
        client, "https://api.github.com/repos/someone/presets/contents/config/detector"
    )
    assert [preset.id for preset in found] == ["general"]
    assert found[0].detector["detection"]["interval"] == 2
    assert any("future.json" in record.getMessage() for record in caplog.records)


@pytest.mark.anyio
async def test_a_published_folder_that_cannot_be_read_is_an_error_so_nothing_changes_on_a_guess():
    def answer(request):
        return httpx.Response(503)

    with pytest.raises(httpx.HTTPStatusError):
        await published(
            httpx.AsyncClient(transport=httpx.MockTransport(answer)),
            "https://api.github.com/x",
        )


def test_a_published_preset_replaces_the_bundled_one_of_its_name_and_the_others_stay(
    tmp_path,
):
    usual = bundled(tmp_path).detector("general", None)
    newer = type(usual)("general", {**usual.detector, "detection": {"interval": 9}})
    presets = bundled(tmp_path, newer)
    assert presets.detector("general", None) == newer
    assert len(presets.detectors()) == 5


@pytest.mark.anyio
async def test_a_model_counts_as_available_only_when_its_address_answers_or_it_is_kept(
    tmp_path,
):
    asked = []

    def answer(request):
        asked.append((request.url.path, request.headers["range"]))
        return httpx.Response(
            206 if request.url.path == "/there.onnx" else 404, content=b"m"
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    assert await downloadable(
        client, tmp_path, ["yolo26l.pt", None, "https://models.example/there.onnx"]
    )
    assert asked == [("/there.onnx", "bytes=0-0")]
    gone = "https://models.example/gone.onnx"
    assert not await downloadable(client, tmp_path, [gone])
    # One the detector keeps already is there without the network.
    kept = (
        tmp_path
        / "models"
        / hashlib.sha256(gone.encode()).hexdigest()[:16]
        / "gone.onnx"
    )
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"model")
    asked.clear()
    assert await downloadable(client, tmp_path, [gone])
    assert asked == []
