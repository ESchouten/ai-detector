"""Preset files, and detectors and kinds that follow them."""

import hashlib
import json

import httpx
import pytest

from aidetector.configuration.detectors import WatchedConfig
from aidetector.configuration.services import AiConnectionConfig, RecipientConfig
from aidetector.server.problems import Problem
from aidetector.server.settings.alerts import save_connection, save_recipient
from aidetector.server.settings.detectors import Chosen, save_detector
from aidetector.server.settings.following import (
    Choice,
    changes_of,
    follow,
    follow_kind,
    newer,
    note_changes,
    refitted,
    without_gone_modes,
)
from aidetector.server.settings.model import changed, read, version, written
from aidetector.server.settings.presets import (
    PresetDetector,
    Presets,
    bundled_directory,
    detector_models,
    preset_settings,
    preset_version,
    with_modes,
)

CONFIG = bundled_directory()
CAMERAS = {
    "barn": {"name": "Barn", "source": "rtsp://camera.local/first"},
    "pen": {"name": "Calving pen", "source": "rtsp://camera.local/second"},
}
WHOLE = WatchedConfig()


@pytest.fixture
def presets(tmp_path):
    return Presets(tmp_path / "presets", preview=True)


@pytest.fixture
def settings():
    return read({"cameras": CAMERAS})


def raw(folder: str, id: str) -> dict:
    return json.loads((CONFIG / folder / f"{id}.json").read_text())


def write(folder, name, value):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(value if isinstance(value, str) else json.dumps(value))


# ---- files ------------------------------------------------------------------------------


def test_the_bundled_detector_presets_are_read_as_they_are_and_get_their_kind(presets):
    found = presets.detectors.all()
    assert with_modes(found) == {
        "calving-catcher": ["low-power"],
        "cow-catcher": ["two-cows"],
        "general": [],
    }
    for id, preset in found.items():
        # Version 1.0 reads these files too and refuses one that says its kind.
        file = raw("detector", id)
        assert "kind" not in file
        # It skips the file of a mode for a `yolo` without a model.
        assert ("model" in file["yolo"]) == ("." not in id)
        assert preset.kind == (None if id == "general" else "cow")
    # The model that looks into a box comes along with the one that finds it.
    trial = found["cow-catcher.two-cows"]
    assert detector_models(trial) == [trial.yolo.model, trial.yolo.contains.model]
    # Its file says too what an alert tells of a cow.
    assert found["cow-catcher"].facts == ("fertility", "inseminated", "production")
    assert found["general"].facts == ()
    assert (
        preset_settings(found["cow-catcher"])["yolo"]
        == raw("detector", "cow-catcher")["yolo"]
    )


def test_the_bundled_identity_preset_brings_a_detector_that_outlines_cows(presets):
    assert with_modes(presets.identities.all()) == {"cow": ["low-power"]}
    cow = presets.identities.get("cow")
    yolo = cow.detector.yolo
    assert cow.kind == "cow"
    assert (yolo.task, yolo.tracking) == ("segment", True)
    assert list(cow.individuals.labels) == list(yolo.confidence)
    assert list(cow.individuals.readers) == ["ear-tag"]
    # Its other mode is the same, and looks less often.
    light = presets.identities.get("cow", "low-power")
    assert light.individuals == cow.individuals
    often, seldom = written(cow.detector), written(light.detector)
    assert often["detection"].pop("interval") == 0.1
    assert seldom["detection"].pop("interval") == 0.4
    assert seldom == often


def test_the_file_of_a_mode_says_only_what_the_mode_changes_in_its_preset(
    presets, tmp_path
):
    own = tmp_path / "presets"
    barn = {"yolo": {"model": "barn.pt", "confidence": 0.7, "frames_min": 9}}
    write(own, "barn.json", {"detection": {"interval": 1}, **barn})
    write(own, "barn.light.json", {"yolo": {"frames_min": 3, "imgsz": 640}})
    light = written(presets.detectors.get("barn", "light"))
    assert light["detection"]["interval"] == 1
    assert light["yolo"] == {
        **{"model": "barn.pt", "confidence": 0.7},
        **{"frames_min": 3, "imgsz": 640},
    }
    # Without a preset of that name, it is a preset like any other.
    write(own, "pen.light.json", barn)
    assert with_modes(presets.detectors.all()) == {"barn": ["light"], "pen.light": []}


def test_an_installations_own_presets_replace_the_bundled_ones_and_count_at_once(
    presets, tmp_path
):
    own = tmp_path / "presets"
    write(own, "barn.json", raw("detector", "cow-catcher"))
    write(own, "barn.quiet.json", raw("detector", "general"))
    write(own, "notes.txt", "not a preset")
    assert with_modes(presets.detectors.all()) == {"barn": ["quiet"]}
    assert presets.detectors.get("barn", "quiet").detection.interval == 1
    (own / "barn.quiet.json").unlink()
    with pytest.raises(Problem, match="preset_gone"):
        presets.detectors.get("barn", "quiet")
    # The other folders stay the bundled ones while it has none of its own.
    assert "cow" in presets.identities.all()


@pytest.mark.parametrize(
    ("value", "detail"),
    [
        ("{not json", "not valid JSON"),
        ([], "settings"),
        ({"yolo": {"model": 5}}, "yolo.model"),
        ({"exporters": {"telegram": {"recipient": "me"}}}, "exporters.telegram"),
    ],
)
def test_an_invalid_preset_file_is_named_and_nothing_is_taken_in_its_place(
    presets, tmp_path, value, detail
):
    write(tmp_path / "presets", "broken.json", value)
    with pytest.raises(Problem) as refused:
        presets.detectors.all()
    assert refused.value.code == "invalid_preset"
    assert refused.value.params["file"] == "broken.json"
    assert detail in refused.value.params["detail"]
    assert presets.detectors.valid() == {}


def test_an_identity_preset_is_for_one_kind_and_its_detector_follows_and_outlines(
    presets, tmp_path
):
    cow, own = raw("identity", "cow"), tmp_path / "presets" / "identity"
    write(own, "barn.json", {"individuals": cow["individuals"]})
    assert presets.identities.get("barn").detector is None
    yolo = {**cow["detector"]["yolo"], "task": "detect"}
    goat = {**cow["individuals"]["cow"], "labels": ["goat"]}
    for value, detail in [
        ({"individuals": {**cow["individuals"], "goat": goat}}, "individuals"),
        ({**cow, "detector": {"yolo": yolo}}, "follows and outlines"),
    ]:
        write(own, "barn.json", value)
        with pytest.raises(Problem) as refused:
            presets.identities.all()
        assert detail in refused.value.params["detail"]


def github(folders: dict):
    """GitHub with these folders of files, and nothing else."""

    def answer(request: httpx.Request) -> httpx.Response:
        *_, folder, name = request.url.path.split("/")
        if request.url.host == "api.github.com":
            files = folders.get(name)
            if files is None:
                return httpx.Response(503)
            return httpx.Response(
                200,
                json=[
                    {"name": file, "download_url": f"https://raw.example/{name}/{file}"}
                    for file in files
                ],
            )
        return httpx.Response(200, json=folders[folder][name])

    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


@pytest.mark.anyio
async def test_what_is_published_replaces_the_bundled_preset_of_that_name_unless_it_is_unusable(
    tmp_path, caplog
):
    presets = Presets(tmp_path / "presets", preview=False)
    general = {**raw("detector", "general"), "detection": {"interval": 9}}
    client = github(
        {
            "kind": {},
            "detector": {
                "general.light.json": {"yolo": {"model": "light.pt"}},
                "general.json": general,
                "cow-catcher.json": {**general, "yolo": {"model": 5}},
                "README.md": "about the presets",
            },
            "identity": {},
        }
    )
    await presets.fetch(client)
    assert presets.detectors.get("general").detection.interval == 9
    light = presets.detectors.get("general", "light")
    assert (light.detection.interval, light.yolo.model) == (9, "light.pt")
    assert presets.detectors.get("cow-catcher").yolo.confidence == 0.88
    assert "cow-catcher.json" in caplog.text


@pytest.mark.anyio
async def test_a_published_folder_that_cannot_be_read_changes_nothing(tmp_path):
    presets = Presets(tmp_path / "presets", preview=False)
    before = presets.detectors.all()
    with pytest.raises(httpx.HTTPStatusError):
        await presets.fetch(github({}))
    assert presets.detectors.all() == before


# ---- detectors that follow a preset -----------------------------------------------------


def watching(settings, presets, id, camera="barn", mode=None, **chosen):
    choice = Chosen(id, Choice(id, mode), {camera: WHOLE}, **chosen)
    return save_detector(settings, None, choice, presets.detectors.all())[0]


def with_newer(presets, id, **changes):
    """The presets once `id` gives something else."""
    found = presets.detectors.all()
    preset = PresetDetector.model_validate({**written(found[id]), **changes})
    return {**found, id: preset}


NEW_MODEL = {"model": "https://models.example.test/v18.pt", "imgsz": 800}


def test_a_detector_takes_the_new_model_of_its_preset_and_keeps_what_was_chosen(
    settings, presets
):
    settings, _ = save_recipient(
        settings,
        None,
        RecipientConfig(name="Me", token="t", chat="1"),
        None,
        True,
        {},
    )
    settings, _ = save_connection(settings, None, AiConnectionConfig(model=("m",)))
    settings = watching(settings, presets, "calving-catcher", "pen")
    choice = Chosen(
        "Entrance",
        Choice("cow-catcher"),
        {
            "barn": WHOLE,
            "pen": WatchedConfig.model_validate({"area": [[0, 0], [1, 0], [1, 1]]}),
        },
        recipients=["recipient-1"],
        connection="connection-1",
    )
    before, id = save_detector(settings, None, choice, presets.detectors.all())
    released = with_newer(presets, "cow-catcher", yolo=NEW_MODEL)
    assert list(newer(before, released, {})[0]) == ["cow-catcher"]

    after = follow(before, released, {})
    assert written(after.detectors[id].yolo) == NEW_MODEL
    then, now = before.detectors[id], after.detectors[id]
    assert changed(now, yolo=then.yolo, preset=then.preset) == then
    assert after.detectors["detector-1"] == before.detectors["detector-1"]
    # There is nothing left to do then.
    assert newer(after, released, {}) == ({}, {})
    assert follow(after, released, {}) == after
    assert note_changes(after) == after


@pytest.mark.anyio
async def test_a_detector_moves_on_once_the_new_model_is_here(
    installation, outside, monkeypatch
):
    presets = installation.presets
    monkeypatch.setattr(presets, "source", "")
    await installation.change(
        lambda _: watching(read({"cameras": CAMERAS}), presets, "cow-catcher")
    )
    presets.detectors.newer = with_newer(presets, "cow-catcher", yolo=NEW_MODEL)

    async def after(answer):
        outside.replies["models.example.test"] = lambda _: answer
        await installation.take_newer_presets()
        [detector] = installation.settings.detectors.values()
        return detector.yolo.model

    assert await after(httpx.Response(404)) != NEW_MODEL["model"]
    assert await after(httpx.Response(200, content=b"model")) == NEW_MODEL["model"]
    [model] = installation.paths.models.rglob("*.pt")
    assert model.read_bytes() == b"model"


def test_a_class_that_a_preset_gets_begins_as_the_preset_has_it_with_its_question(
    settings, presets
):
    settings, ai = save_connection(settings, None, AiConnectionConfig(model=("m",)))
    general = {"prompt": "Is she calving?"}
    tail = {"classes": ["tail_up"], "prompt": "Is her tail raised?"}
    asking = with_newer(presets, "calving-catcher", vlm=[general, tail])
    calving = asking["calving-catcher"]
    # As it was before it could look for a raised tail.
    before = written(calving)
    del before["classes_off"], before["yolo"]["confidence"]["tail_up"]
    presets.detectors.newer = {"calving-catcher": PresetDetector.model_validate(before)}
    settings = watching(
        settings, presets, "calving-catcher", connection=ai, classes_off=["calf"]
    )
    own = written(settings)
    own["detectors"]["detector-1"]["vlm"] = [{"prompt": "My own?", "connection": ai}]
    settings = read(own)

    [followed] = follow(settings, asking, {}).detectors.values()
    assert followed.yolo == calving.yolo
    assert followed.classes_off == ("tail_up", "calf")
    [mine, brought] = followed.vlm
    assert (mine.prompt, brought.prompt) == ("My own?", tail["prompt"])
    assert (mine.connection, brought.connection) == (ai, ai)

    # What a person then switches on, or no longer asks, is not brought back.
    own["detectors"]["detector-1"] = {
        **written(followed),
        "classes_off": [],
        "vlm": [general],
    }
    looking = read(own)
    assert follow(looking, asking, {}) == looking
    assert note_changes(looking) == looking


def test_ai_is_asked_nothing_any_more_once_the_preset_has_no_question(
    settings, presets
):
    settings, ai = save_connection(settings, None, AiConnectionConfig(model=("m",)))
    own = written(watching(settings, presets, "calving-catcher"))
    mine = own["detectors"]["detector-1"]
    mine["vlm"] = [{"prompt": "Is she calving?", "connection": ai}]
    now = presets.detectors.all()
    [followed] = follow(read(own), now, {}).detectors.values()
    assert not followed.vlm

    mine["preset"]["auto_update"] = False
    kept = read(own)
    assert follow(kept, now, {}) == kept


def test_a_detector_gets_the_facts_that_its_preset_has_alerts_tell(settings, presets):
    settings = watching(settings, presets, "cow-catcher")
    told = with_newer(presets, "cow-catcher", facts=["lactation"])
    [detector] = follow(settings, told, {}).detectors.values()
    assert detector.facts == ("lactation",)
    assert follow(settings, presets.detectors.all(), {}) == settings


def test_a_detector_in_a_mode_of_its_preset_follows_that_mode(settings, presets):
    settings = watching(settings, presets, "calving-catcher", mode="low-power")
    # The preset itself looks more often, which is not something newer.
    assert newer(settings, presets.detectors.all(), {}) == ({}, {})
    released = with_newer(presets, "calving-catcher.low-power", yolo=NEW_MODEL)
    [detector] = follow(settings, released, {}).detectors.values()
    assert detector.yolo.imgsz == 800
    assert (detector.preset.id, detector.preset.mode) == (
        "calving-catcher",
        "low-power",
    )


def test_the_alerts_of_a_detector_look_as_its_preset_says(settings, presets):
    settings, me = save_recipient(
        settings, None, RecipientConfig(name="Me", token="t", chat="1"), None, True, {}
    )
    settings = watching(settings, presets, "calving-catcher", recipients=[me])

    def alert(settings):
        [detector] = settings.detectors.values()
        [alert] = detector.exporters.telegram
        return written(alert)

    look = raw("detector", "calving-catcher")["exporters"]["telegram"]
    assert alert(settings) == {"recipient": me, **look}
    exporters = {"disk": {}, "telegram": {"alert_every": 3}}
    released = with_newer(presets, "calving-catcher", exporters=exporters)
    # What the preset no longer sets goes.
    assert alert(follow(settings, released, {})) == {"recipient": me, "alert_every": 3}


def test_a_detector_with_automatic_updates_off_keeps_its_model_until_they_are_on(
    settings, presets
):
    settings = watching(settings, presets, "cow-catcher")
    released = with_newer(presets, "cow-catcher", yolo=NEW_MODEL)

    def updating(settings, auto_update):
        choice = Choice("cow-catcher", auto_update=auto_update)
        chosen = Chosen("Cow Catcher", choice, {"barn": WHOLE})
        return save_detector(settings, "detector-1", chosen, released)[0]

    held = updating(settings, False)
    assert follow(held, released, {}) == held
    assert held.detectors["detector-1"].yolo.confidence == 0.88
    [detector] = follow(updating(held, True), released, {}).detectors.values()
    assert detector.yolo.imgsz == 800


@pytest.mark.parametrize(
    ("more", "saved"),
    [
        ({}, "708de73ca71ea031e1d8231926fd04f8ee4e690b8ff75f85f944227793b982bd"),
        (
            {"vlm": [{"prompt": "Is it there?", "strategy": "VIDEO"}]},
            "708de73ca71ea031e1d8231926fd04f8ee4e690b8ff75f85f944227793b982bd",
        ),
        (
            {"kind": "cow", "facts": ["inseminated"]},
            "70eb43a2fbbbd5489652d6c8bcae5d4dd45d8e899c017539af90ad927d9ea2c6",
        ),
    ],
)
def test_the_version_of_a_preset_stays_that_of_earlier_releases(more, saved):
    # Settings hold it: computed otherwise, every detector would stop following
    # its preset at the next update.
    detector = {
        **more,
        "yolo": {"confidence": 0.50, "model": "yolo11n.pt"},
        "detection": {"interval": 1.0},
    }
    assert preset_version(PresetDetector.model_validate(detector)) == saved


def test_numbers_are_named_as_a_browser_writes_them():
    numbers = [0.00001, 1e-7, 1.5e-7, 2.0, 1e21, 1e20, True, None]
    text = "[0.00001,1e-7,1.5e-7,2,1e+21,100000000000000000000,true,null]"
    assert version(numbers) == hashlib.sha256(text.encode()).hexdigest()


# ---- what a person changed of a preset's settings ----------------------------------------


def edited(settings, id="detector-1", **changes):
    """The settings after a person changed some of a detector as text. None
    takes a setting out."""
    saved = written(settings)
    for part, values in changes.items():
        present = saved["detectors"][id].setdefault(part, {})
        for name, value in values.items():
            present.pop(name, None)
            if value is not None:
                present[name] = value
    return note_changes(read(saved), settings)


def test_a_setting_that_was_changed_stays_and_all_others_follow_the_preset(
    settings, presets
):
    before = watching(settings, presets, "cow-catcher")
    chosen = before.detectors["detector-1"]
    assert changes_of(chosen) == []
    settings = edited(
        before,
        yolo={"confidence": 0.8, "cooldown": 60, "time_max": None},
        detection={"interval": 0.5},
    )
    detector = settings.detectors["detector-1"]
    assert written(detector.preset) == {
        **written(chosen.preset),
        "original": {
            "detection": {"interval": 0.2},
            "yolo": {"confidence": 0.88, "cooldown": None, "time_max": 50},
        },
    }
    assert set(changes_of(detector)) == {
        "detection.interval",
        *("yolo.confidence", "yolo.cooldown", "yolo.time_max"),
    }
    assert newer(settings, presets.detectors.all(), {}) == ({}, {})

    gives = {**written(chosen.yolo), **NEW_MODEL, "confidence": 0.6}
    released = with_newer(presets, "cow-catcher", yolo=gives)
    settings = follow(settings, released, {})
    detector = settings.detectors["detector-1"]
    expected = {**gives, "confidence": 0.8, "cooldown": 60}
    del expected["time_max"]
    assert written(detector.yolo) == expected
    assert detector.detection.interval == 0.5
    assert detector.preset.version == preset_version(released["cow-catcher"])
    assert detector.preset.original["yolo"]["confidence"] == 0.6
    assert newer(settings, released, {}) == ({}, {})
    assert note_changes(settings) == settings

    # What is given its value back follows the preset again.
    settings = edited(
        settings,
        yolo={"confidence": 0.6, "cooldown": None, "time_max": 50},
        detection={"interval": 0.2},
    )
    assert settings == follow(before, released, {})


def test_changes_are_undone_for_what_the_preset_gave(settings, presets):
    settings, me = save_recipient(
        settings, None, RecipientConfig(name="Me", token="t", chat="1"), None, True, {}
    )
    chosen = watching(settings, presets, "calving-catcher", recipients=[me])
    own = edited(chosen, yolo={"confidence": 0.5, "imgsz": 960})
    alerts = [{"recipient": me, "include_video": True, "timeout": 60}]
    own = edited(own, exporters={"telegram": alerts})
    [detector] = own.detectors.values()
    assert detector.classes_off == ("tail_up",)
    assert changes_of(detector) == [
        *("yolo.confidence", "yolo.imgsz"),
        *("include_plot", "include_video"),
    ]

    def saving(**more):
        # It names no classes with one confidence for all, so none are chosen.
        choice = Choice("calving-catcher")
        pen = Chosen("Pen", choice, {"pen": WHOLE}, [me], classes_off=[], **more)
        saved, id = save_detector(own, "detector-1", pen, presets.detectors.all())
        return saved.detectors[id]

    kept = saving()
    assert (kept.yolo, kept.exporters) == (detector.yolo, detector.exporters)
    undone = saving(undo_changes=True)
    [before] = chosen.detectors.values()
    assert (undone.name, undone.preset) == ("Pen", before.preset)
    assert (undone.yolo, undone.classes_off) == (before.yolo, before.classes_off)
    # What the preset says nothing of stays.
    [alert] = undone.exporters.telegram
    assert (alert.include_video, alert.include_plot, alert.timeout) == (False, True, 60)
    assert changes_of(undone) == []


def test_a_model_of_its_own_ends_following_a_preset(settings, presets):
    settings = watching(settings, presets, "cow-catcher")
    own = edited(settings, yolo={"model": "own.pt"})
    [detector] = own.detectors.values()
    assert detector.preset is None and detector.yolo.model == "own.pt"
    released = with_newer(presets, "cow-catcher", yolo=NEW_MODEL)
    assert follow(own, released, {}) == own


def test_nothing_says_what_was_changed_when_nobody_knows_what_the_preset_gave(
    settings, presets
):
    settings = watching(settings, presets, "cow-catcher")
    saved = written(settings)
    saved["detectors"]["detector-1"]["yolo"]["confidence"] = 0.7
    [detector] = note_changes(read(saved)).detectors.values()
    assert detector.preset is None and detector.yolo.confidence == 0.7


def test_a_class_that_a_preset_loses_goes_with_what_was_changed_for_it(
    settings, presets
):
    settings = watching(settings, presets, "calving-catcher", classes_off=["calf"])
    [detector] = settings.detectors.values()
    yolo = written(detector.yolo)
    settings = edited(
        settings,
        yolo={
            "confidence": {**yolo["confidence"], "legs": 0.5, "head": 0.5},
            "cooldown": {**yolo["cooldown"], "legs": 60},
            "include_trailing_time": 2,
        },
    )
    [detector] = settings.detectors.values()
    assert "yolo.confidence.legs" in changes_of(detector)
    renamed = json.loads(json.dumps(yolo).replace('"legs"', '"feet"'))
    released = with_newer(
        presets, "calving-catcher", yolo={**renamed, "model": "v12.pt"}
    )
    settings = follow(settings, released, {})
    [detector] = settings.detectors.values()
    assert written(detector.yolo) == {
        **renamed,
        "model": "v12.pt",
        "confidence": {**renamed["confidence"], "head": 0.5},
        "include_trailing_time": 2,
    }
    assert detector.classes_off == ("calf",)
    assert follow(settings, released, {}) == settings


def test_classes_stay_on_and_off_when_the_confidence_is_changed_for_all_or_for_some(
    settings, presets
):
    settings = watching(settings, presets, "calving-catcher", classes_off=["calf"])
    settings = watching(settings, presets, "general")
    settings = edited(settings, yolo={"confidence": 0.5})
    cows = {"cow": 0.4, "person": 0.6}
    settings = edited(settings, "detector-2", yolo={"confidence": cows})
    saved = written(settings)
    saved["detectors"]["detector-2"]["classes_off"] = ["person"]
    settings = read(saved)
    found = presets.detectors.all()
    for id in ("calving-catcher", "general"):
        yolo = {**written(found[id].yolo), "imgsz": 960}
        found = {**found, id: with_newer(presets, id, yolo=yolo)[id]}
    settings = follow(settings, found, {})
    assert [
        (d.yolo.imgsz, d.yolo.confidence, d.classes_off)
        for d in settings.detectors.values()
    ] == [(960, 0.5, ("calf",)), (960, cows, ("person",))]
    assert follow(settings, found, {}) == settings


def test_newer_settings_that_do_not_go_with_what_was_changed_are_left(
    settings, presets
):
    settings = watching(settings, presets, "cow-catcher")
    settings = watching(settings, presets, "general")
    settings = edited(settings, yolo={"confidence": {"mounting": 0.7}})
    follows = {
        "model": "both.pt",
        "confidence": {"mounting": 0.8, "cow": 0.3},
        "tracking": {"cow": True},
    }
    released = with_newer(presets, "cow-catcher", yolo=follows)
    released |= {"general": with_newer(presets, "general", yolo=NEW_MODEL)["general"]}
    after = follow(settings, released, {})
    assert after.detectors["detector-1"] == settings.detectors["detector-1"]
    assert after.detectors["detector-2"].yolo.imgsz == 800


def test_a_telegram_setting_that_was_changed_stays_and_all_others_follow_the_preset(
    settings, presets
):
    def someone(settings, name, chat):
        person = RecipientConfig(name=name, token="t", chat=chat)
        return save_recipient(settings, None, person, ["detector-1"], True, released)[0]

    def alerts(settings):
        [detector] = settings.detectors.values()
        return [written(alert) for alert in detector.exporters.telegram]

    released = presets.detectors.all()
    settings = watching(settings, presets, "calving-catcher")
    settings = someone(settings, "Group", "456")
    group = {
        "recipient": "recipient-1",
        **{"include_video": True, "include_plot": True, "timeout": 60},
    }
    settings = edited(settings, exporters={"telegram": [group]})
    [detector] = settings.detectors.values()
    assert changes_of(detector) == ["include_video"]
    assert follow(settings, released, {}) == settings

    # Whom it alerts from now on gets what the preset gives.
    settings = someone(settings, "Phone", "123")
    look = {"include_video": False, "include_plot": False, "alert_every": 2}
    exporters = {"disk": {}, "telegram": look}
    released = with_newer(presets, "calving-catcher", exporters=exporters)
    settings = follow(settings, released, {})
    assert alerts(settings) == [
        {**group, "include_plot": False, "alert_every": 2},
        {"recipient": "recipient-2", **look},
    ]
    assert newer(settings, released, {}) == ({}, {})


def test_alerts_from_before_the_look_of_a_preset_was_noted_take_it_once(
    settings, presets
):
    settings, me = save_recipient(
        settings, None, RecipientConfig(name="Me", token="t", chat="1"), None, True, {}
    )
    saved = written(watching(settings, presets, "calving-catcher", recipients=[me]))
    detector = saved["detectors"]["detector-1"]
    del detector["preset"]["telegram"]
    detector["exporters"]["telegram"] = [
        {"recipient": me, "include_video": True, "alert_every": 2}
    ]
    settings = follow(read(saved), presets.detectors.all(), {})
    [detector] = settings.detectors.values()
    [alert] = detector.exporters.telegram
    assert (alert.include_video, alert.include_plot, alert.alert_every) == (
        *(False, True),
        2,
    )
    assert detector.preset.telegram == {"include_video": False, "include_plot": True}
    assert follow(settings, presets.detectors.all(), {}) == settings


# ---- kinds that follow a preset ---------------------------------------------------------


@pytest.fixture
def cows(settings, presets):
    """Settings that follow cows in the barn."""
    cow = presets.identities.get("cow")
    return follow_kind(settings, Choice("cow"), cow, {"barn": WHOLE})


@pytest.fixture
def heavy(presets):
    """A heavier mode of `cow`, which none of the bundled files is."""
    file = raw("identity", "cow")
    file["detector"]["yolo"]["model"] = "heavy.pt"
    return presets.identities.read("cow.high-power", file)


def with_newer_identity(presets, **numbers):
    """The identity presets once `cow` has other numbers."""
    file = raw("identity", "cow")
    file["individuals"]["cow"].update(numbers)
    return {"cow": presets.identities.read("cow", file)}


def test_a_kind_and_its_detector_move_on_with_their_preset(cows, presets):
    released = with_newer_identity(presets, precision=0.95)
    assert list(newer(cows, {}, released)[1]) == ["cow"]
    after = follow(cows, {}, released)
    assert after.individuals["cow"].precision == 0.95
    assert after.detectors.keys() == cows.detectors.keys()
    assert newer(after, {}, released) == ({}, {})
    assert note_changes(after) == after


def test_a_kind_follows_the_preset_itself_once_the_mode_it_followed_is_gone(
    cows, presets, heavy
):
    presets = presets.identities.all()
    both = {**presets, "cow.high-power": heavy}
    settings = follow_kind(cows, Choice("cow", "high-power"), heavy)
    assert without_gone_modes(settings, both) == settings
    assert newer(settings, {}, both) == ({}, {})
    # Nothing says that it is gone while the presets cannot be read.
    assert without_gone_modes(settings, {}) == settings

    moved = without_gone_modes(settings, presets)
    assert moved.individuals["cow"].preset.mode is None
    assert note_changes(moved) == moved
    assert list(newer(moved, {}, presets)[1]) == ["cow"]
    assert follow(moved, {}, presets) == cows
    # The same when this version cannot read what an earlier one saved.
    saved = written(settings)
    saved["individuals"]["cow"]["gone_by_now"] = 5
    assert refitted(saved, presets) == cows


def test_a_kind_tuned_outside_the_app_stops_following_its_preset(cows):
    tuned = written(cows)
    tuned["individuals"]["cow"]["precision"] = 0.5
    assert note_changes(read(tuned)).individuals["cow"].preset is None


def test_settings_from_before_a_number_was_asked_are_refitted_to_the_preset(
    cows, presets
):
    saved = written(cows)
    del saved["individuals"]["cow"]["pictures"]["visit"]
    saved["individuals"]["cow"]["gone_by_now"] = 5
    with pytest.raises(Problem):
        read(saved)
    assert refitted(saved, presets.identities.all()) == cows
    # It helps with nothing else that is wrong.
    assert refitted({**saved, "cameras": 5}, presets.identities.all()) is None
    assert refitted({"individuals": {"cow": {}}}, presets.identities.all()) is None
