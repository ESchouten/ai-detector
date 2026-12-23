import json

import pytest
from pydantic import ValidationError

from aidetector.configuration.common import source_kind
from aidetector.configuration.detectors import (
    DetectorConfig,
    DiskConfig,
    WatchedConfig,
    WebhookConfig,
    YoloConfig,
)
from aidetector.configuration.individuals import IndividualsConfig
from aidetector.configuration.services import (
    AgrigateConfig,
    AiConnectionConfig,
    HealthcheckConfig,
    RecipientConfig,
)
from aidetector.configuration.settings import (
    CameraConfig,
    Config,
    ConfigurationError,
    load_config,
)
from tests.support.individuals import READER_RULES, cow
from tests.support.settings import watching


def test_tracking_is_one_value_for_every_class_or_a_value_per_class():
    assert YoloConfig(model="barn.pt").followed == frozenset()
    # Every class followed, as before: none is kept out of events.
    assert YoloConfig(model="barn.pt", tracking=True).followed == frozenset()
    mixed = YoloConfig(
        model="barn.pt", task="segment", tracking={"cow": True, "mounting": False}
    )
    assert mixed.followed == {"cow"}
    with pytest.raises(ValidationError, match="at least one class"):
        YoloConfig(model="barn.pt", tracking={"cow": False})
    with pytest.raises(ValidationError, match="confidence map"):
        YoloConfig(model="barn.pt", tracking={"cow": True}, confidence={"legs": 0.6})


def test_scalar_and_list_representations_normalize_at_boundary():
    one = DetectorConfig.model_validate(
        {
            "cameras": {"barn": {}},
            "vlm": {"prompt": "Detect?"},
            "exporters": {"disk": {}, "webhook": {"url": "https://example.test"}},
        }
    )
    many = DetectorConfig.model_validate(
        {
            "cameras": {"barn": {}},
            "vlm": [{"prompt": "Detect?"}],
            "exporters": {"disk": [{}], "webhook": [{"url": "https://example.test"}]},
        }
    )
    assert one == many
    connection = AiConnectionConfig(model="provider/model")
    assert connection == AiConnectionConfig(model=["provider/model"])
    assert connection.model == ("provider/model",)


def test_a_question_waits_until_it_has_someone_to_ask():
    question = {"prompt": "Is the event visible?"}
    settings = watching("video.mp4", vlm=question)
    settings["ai_connections"] = {"gemini": {"model": "gemini/flash", "key": "key"}}
    waiting = Config.model_validate(settings)
    detector = waiting.detectors["detector-1"]
    assert waiting.questions(detector) == ()
    assert detector.vlm[0].prompt == "Is the event visible?"
    assert Config.model_validate_json(waiting.model_dump_json(by_alias=True)) == waiting
    asked = {"vlm": question | {"connection": "gemini"}}
    config = Config.model_validate(
        settings | {"detectors": {"mounts": asked | {"cameras": {"barn": {}}}}}
    )
    [(_, connection)] = config.questions(config.detectors["mounts"])
    assert connection.model == ("gemini/flash",)


@pytest.mark.parametrize(
    "detector, problem",
    [
        ({"vlm": {"prompt": "Seen?", "connection": "gone"}}, "AI connection: gone"),
        ({"exporters": {"telegram": {"recipient": "gone"}}}, "recipient: gone"),
        ({"exporters": {"alarm": True}}, "alarm that is not set up"),
    ],
)
def test_a_detector_only_uses_services_that_are_there(detector, problem):
    with pytest.raises(ValidationError, match=problem):
        Config.model_validate(watching("0", **detector))


def test_settings_of_version_1_0_say_how_they_are_converted(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"detectors": [{"detection": {"source": "rtsp://a:secret@b"}}]}')
    with pytest.raises(ConfigurationError, match="form of version 1.0") as error:
        load_config(path)
    assert "secret" not in str(error.value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"frames_min": 0},
        {"confidence": -0.1},
        {"confidence": 1.1},
        {"confidence": {"cow": float("nan")}},
        {"confidence": {}},
        {"cooldown": -1},
        {"cooldown": {}},
        {"time_max": 0},
        {"timeout": -1},
        {"strategy": "LATEST"},
    ],
)
def test_invalid_yolo_settings_fail_at_input_boundary(overrides):
    with pytest.raises(ValidationError):
        YoloConfig.model_validate({"model": "model.pt", **overrides})


@pytest.mark.parametrize(
    "source, kind",
    [
        ("0", "stream"),
        ("rtsps://camera/live.mp4", "stream"),
        ("tcp://camera:8000", "stream"),
        ("udp://camera:8000", "stream"),
        ("udp://@239.0.0.1:1234", "stream"),
        ("rtsp://user:p%40ss@[::1]:554/live?token=fake", "stream"),
        ("http://camera", "stream"),
        ("HTTPS://camera/live", "stream"),
        ("https://camera/video.MP4?token=fake#clip", "video"),
        ("video.mp4", "video"),
        (r"C:\recordings\video.mp4", "video"),
        ("camera#1.png", "image"),
        ("camera?1.png", "image"),
        ("image.JPG", "image"),
    ],
)
def test_supported_source_syntax_has_one_classification(source, kind):
    camera = CameraConfig(source=source)
    assert camera.source == source
    assert source_kind(camera.source) == kind
    assert camera.live is (kind == "stream")


def test_cameras_are_named_once_and_watched_by_their_ids():
    def settings(cameras, *watched):
        return Config.model_validate(
            {
                "cameras": {name: {"source": at} for name, at in cameras.items()},
                "detectors": {"mounts": {"cameras": {name: {} for name in watched}}},
            }
        )

    # A camera that no detector watches is one all the same.
    config = settings({"barn": "0", "yard": " rtsp://yard "}, "barn")
    assert config.cameras["yard"].source == "rtsp://yard"
    with pytest.raises(ValidationError, match="Two cameras have the same source"):
        settings({"barn": "0", "yard": "0"}, "barn")
    with pytest.raises(ValidationError, match="has an unknown camera: yard"):
        settings({"barn": "0"}, "barn", "yard")
    with pytest.raises(ValidationError, match="separate detector definitions"):
        settings({"barn": "0", "yard": "video.mp4"}, "barn", "yard")
    settings({"barn": "image.png", "yard": "video.mp4"}, "barn", "yard")
    with pytest.raises(ValidationError):
        settings({"barn": "0"})
    for name in ("Barn", "", "../barn", "a.b", "-", "a" * 33):
        with pytest.raises(ValidationError):
            settings({name: "0"}, name)


def test_a_watched_area_has_at_least_three_corners_in_the_picture():
    triangle = ((0, 0), (1, 0), (0.5, 1))
    assert WatchedConfig(area=triangle).area == triangle
    for area in (triangle[:2], ((0, 0), (1.5, 0), (0.5, 1))):
        with pytest.raises(ValidationError):
            WatchedConfig(area=area)


@pytest.mark.parametrize(
    "source",
    [
        "rtsp://private-secret@[bad",
        "rtsp://private-secret@camera with spaces/live",
        "http://private-secret@camera with spaces/live",
        "rtsp://private-secret@camera:65536/live",
        "tcp://private-secret@camera:notaport",
        "rtsp://private-secret@camera\n/live",
    ],
)
def test_malformed_source_url_error_does_not_echo_credentials(tmp_path, source):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(watching(source)))
    with pytest.raises(ConfigurationError, match="Source URL is invalid") as error:
        load_config(path)
    assert "private-secret" not in str(error.value)


@pytest.mark.parametrize("model", [WebhookConfig, HealthcheckConfig])
@pytest.mark.parametrize(
    "url",
    [
        "https://private:secret@",
        "http://:8080",
        "https://host:invalid",
        "https://host:65536",
        "https://camera with spaces/",
        "http:camera",
        "http:/camera",
        "ftp://camera/",
    ],
)
def test_http_destinations_reject_invalid_urls(model, url):
    with pytest.raises(ValidationError):
        model(url=url)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:80",
        "https://[::1]:8080/health",
        "HTTPS://user:token@host:8080/path?signature=a%2Fb#fragment",
    ],
)
def test_valid_http_destination_urls_are_preserved(url):
    assert HealthcheckConfig(url=url).url == url


def test_malformed_http_url_error_does_not_echo_url_contents(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(watching("0") | {"health": {"url": "https://[private-secret]"}})
    )
    with pytest.raises(ConfigurationError) as error:
        load_config(path)
    assert "private-secret" not in str(error.value)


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
def test_disk_directory_requires_one_category_name(directory):
    with pytest.raises(ValidationError):
        DiskConfig.model_validate({"directory": directory})


@pytest.mark.parametrize(
    "directory", [None, "mounts", "Camera 1", "animals.v2", ".hidden"]
)
def test_single_disk_category_names_are_preserved(directory):
    config = DiskConfig.model_validate({"directory": directory})
    assert config.model_dump(mode="json")["directory"] == directory


def test_config_loading_is_read_only(tmp_path):
    path = tmp_path / "config.json"
    content = json.dumps(watching("video.mp4"), indent=3)
    path.write_text(content)
    before = path.stat().st_mtime_ns
    config = load_config(path)
    assert config.cameras["barn"].source == "video.mp4"
    assert path.read_text() == content
    assert path.stat().st_mtime_ns == before


def test_missing_config_is_not_created(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(ConfigurationError, match="not found"):
        load_config(path)
    assert not path.exists()


def test_invalid_config_is_not_replaced_or_echoed(tmp_path):
    path = tmp_path / "config.json"
    content = json.dumps({"detectors": [], "secret": "private-token"})
    path.write_text(content)
    with pytest.raises(ConfigurationError) as raised:
        load_config(path)
    assert "private-token" not in str(raised.value)
    assert path.read_text() == content


def test_defaults_are_deterministic_and_secrets_do_not_appear_in_repr():
    assert YoloConfig(model="model.pt").frames_min == 3
    assert "private-token" not in repr(
        RecipientConfig(token="private-token", chat="chat")
    )
    assert "private-key" not in repr(
        AiConnectionConfig(model=("model",), key="private-key")
    )
    assert "camera-password" not in repr(
        CameraConfig(source="rtsp://user:camera-password@camera")
    )


def test_invalid_file_encoding_is_a_config_error_without_exposing_contents(tmp_path):
    path = tmp_path / "config.json"
    original = b'{"key": "private-secret-\xff"}'
    path.write_bytes(original)
    with pytest.raises(ConfigurationError, match="must use UTF-8") as error:
        load_config(path)
    assert "private-secret" not in str(error.value)
    assert path.read_bytes() == original


def following(tracking=True, task="segment", **settings):
    yolo = {"model": "cows-seg.pt", "task": task, "tracking": tracking}
    return watching("barn.mp4", yolo=yolo) | settings


def test_individuals_need_a_tracking_detector_with_a_segmentation_model():
    individuals = {"cow": cow(model="herd.onnx", labels="cow")}
    config = Config.model_validate(following(individuals=individuals))
    assert config.individuals == {
        "cow": IndividualsConfig(
            **individuals["cow"] | {"labels": ("cow",), "precision": 0.99}
        )
    }
    for wrong in ({"tracking": False}, {"task": "detect"}):
        with pytest.raises(ValidationError, match="tracking and a segmentation model"):
            Config.model_validate(following(**wrong, individuals=individuals))


def test_each_kind_of_individual_has_labels_of_its_own():
    def kinds(goat):
        both = {"cow": cow(labels=["cow", "calf"]), "goat": cow(labels=goat)}
        return Config.model_validate(following(individuals=both)).individuals

    assert list(kinds("goat")) == ["cow", "goat"]
    with pytest.raises(ValidationError, match="Two kinds .* have the label calf"):
        kinds(["goat", "calf"])
    with pytest.raises(ValidationError):
        Config.model_validate(following(individuals={"A cow": cow()}))


def test_an_outside_system_has_an_address_and_a_token_that_is_not_shown():
    agrigate = AgrigateConfig(url="http://localhost:8099", token="farm-secret")
    assert "farm-secret" not in repr(agrigate)
    with pytest.raises(ValidationError, match="Agrigate's URL is invalid"):
        AgrigateConfig(url="localhost:8099")


def test_a_camera_sees_the_exits_of_a_providers_places():
    def exits(marked):
        camera = {"source": "0", "exits": {"agrigate": {"Robot 1": marked}}}
        return CameraConfig.model_validate(camera).exits["agrigate"]["Robot 1"]

    assert exits((0.5, 0.4)) == (0.5, 0.4)
    assert exits("auto") == "auto"
    # Only a point: an area, as an earlier version marked there, is no exit.
    triangle = ((0, 0), (1, 0), (0.5, 1))
    for invalid in ((0.5, 0.4, 0.3), (0.5, 1.4), triangle, False, True, None, "Auto"):
        with pytest.raises(ValidationError):
            exits(invalid)
    with pytest.raises(ValidationError):
        CameraConfig.model_validate({"source": "0", "exits": {"other": {}}})


def test_individuals_are_followed_with_or_without_a_model():
    assert IndividualsConfig(**cow(model=None)).model is None
    assert IndividualsConfig(**cow()).model == (
        "https://github.com/jh1410/koe-reid-model/releases/download/v5/"
        "koe_reid_v5_cls768_b1_lb127.onnx"
    )


@pytest.mark.parametrize(
    "model, valid",
    [
        ("models/herd.ONNX", True),
        ("https://example.invalid/herd.onnx?download=1", True),
        ("herd.pt", False),
        ("https://example.invalid/herd", False),
    ],
)
def test_the_individuals_model_must_be_onnx(model, valid):
    try:
        IndividualsConfig(**cow(model=model))
    except ValidationError as error:
        assert not valid
        assert "must be an ONNX file" in str(error)
    else:
        assert valid


def test_a_reader_has_a_name_its_two_models_and_its_numbers():
    tag = {"finder": "words.pt", "reader": "reader.onnx"} | READER_RULES

    def readers(**named):
        named = {name.replace("_", "-"): rules for name, rules in named.items()}
        return IndividualsConfig(**cow(readers=named)).readers

    assert readers() == {}
    read = readers(ear_tag=tag)["ear-tag"]
    assert (read.finder, read.reader) == ("words.pt", "reader.onnx")
    assert read.pattern == r"(\d{4})\d?"
    # Without a pattern every read counts.
    assert readers(ear_tag=tag | {"pattern": None})["ear-tag"].pattern is None
    url = "https://example.invalid/models/words.pt?download=1"
    assert readers(ear_tag=tag | {"finder": url})["ear-tag"].finder == url
    for invalid in (
        {key: value for key, value in tag.items() if key != "reader"},
        tag | {"reader": "reader.pt"},
        # The finder is an Ultralytics checkpoint, the reader an ONNX file.
        tag | {"finder": "words.onnx"},
        tag | {"pattern": "(\\d{4"},
        tag | {"reach": -1},
        # Which cameras it reads is told with the cameras.
        tag | {"cameras": ["barn"]},
        # Its numbers come from the configuration: it has none of its own.
        {key: value for key, value in tag.items() if key != "confidence"},
    ):
        with pytest.raises(ValidationError):
            readers(ear_tag=invalid)
    # Its name is who gave a name and starts its files: no person or place.
    for name in ("person", "agrigate", "Ear tag", ""):
        with pytest.raises(ValidationError):
            readers(**{name: tag})
