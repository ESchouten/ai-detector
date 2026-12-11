import json

import pytest
from pydantic import ValidationError

from aidetector.configuration import (
    Config,
    ConfigurationError,
    DetectorConfig,
    DiskConfig,
    HealthcheckConfig,
    IndividualsConfig,
    SourceConfig,
    TelegramConfig,
    VLMConfig,
    WebhookConfig,
    YoloConfig,
    load_config,
    source_kind,
)
from tests.support.individuals import READER_RULES, cow


def test_scalar_and_list_representations_normalize_at_boundary():
    one = DetectorConfig.model_validate(
        {
            "detection": {"source": "0"},
            "vlm": {"model": "provider/model", "prompt": "Detect?"},
            "exporters": {"disk": {}, "webhook": {"url": "https://example.test"}},
        }
    )
    many = DetectorConfig.model_validate(
        {
            "detection": {"source": ["0"]},
            "vlm": [{"model": ["provider/model"], "prompt": "Detect?"}],
            "exporters": {"disk": [{}], "webhook": [{"url": "https://example.test"}]},
        }
    )
    assert one == many
    assert one.vlm[0].model == ("provider/model",)


def test_prompt_without_key_is_valid_but_connecting_requires_a_model():
    config = Config.model_validate(
        {
            "detectors": [
                {
                    "detection": {"source": "video.mp4"},
                    "vlm": {"key": None, "prompt": "Is the event visible?"},
                }
            ]
        }
    )
    assert config.detectors[0].active_vlm == ()
    assert config.detectors[0].vlm[0].prompt == "Is the event visible?"
    assert Config.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValidationError, match="requires a model"):
        VLMConfig(prompt="Check?", key="test-key")
    with pytest.raises(ValidationError, match="requires a model"):
        VLMConfig(prompt="Check?", model=(), key="")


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
    config = SourceConfig(source=(source,))
    assert config.source == (source,)
    assert source_kind(config.source[0]) == kind


def test_source_groups_are_validated_before_startup():
    with pytest.raises(ValidationError, match="separate detector definitions"):
        SourceConfig(source=("video.mp4", "0"))
    assert SourceConfig(source=("image.png", "video.mp4")).source == (
        "image.png",
        "video.mp4",
    )


def test_areas_belong_to_the_detectors_sources_and_need_three_corners():
    triangle = ((0, 0), (1, 0), (0.5, 1))
    assert SourceConfig(source="0", areas={"0": triangle}).areas == {"0": triangle}
    with pytest.raises(ValidationError, match="one of the detector's sources"):
        SourceConfig(source="0", areas={"1": triangle})
    with pytest.raises(ValidationError):
        SourceConfig(source="0", areas={"0": triangle[:2]})
    with pytest.raises(ValidationError):
        SourceConfig(source="0", areas={"0": ((0, 0), (1.5, 0), (0.5, 1))})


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
    path.write_text(json.dumps({"detectors": [{"detection": {"source": source}}]}))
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
        json.dumps(
            {
                "detectors": [{"detection": {"source": "0"}}],
                "health": {"url": "https://[private-secret]"},
            }
        )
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
    content = '{ "detectors": [{ "detection": {"source": "video.mp4"} }] }\n'
    path.write_text(content)
    before = path.stat().st_mtime_ns
    config = load_config(path)
    assert config.detectors[0].detection.source == ("video.mp4",)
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
        TelegramConfig(token="private-token", chat="chat")
    )
    assert "private-key" not in repr(
        VLMConfig(model=("model",), prompt="Detect?", key="private-key")
    )
    assert "camera-password" not in repr(
        SourceConfig(source=("rtsp://user:camera-password@camera",))
    )


def test_invalid_file_encoding_is_a_config_error_without_exposing_contents(tmp_path):
    path = tmp_path / "config.json"
    original = b'{"key": "private-secret-\xff"}'
    path.write_bytes(original)
    with pytest.raises(ConfigurationError, match="must use UTF-8") as error:
        load_config(path)
    assert "private-secret" not in str(error.value)
    assert path.read_bytes() == original


def tracked(tracking=True, task="segment"):
    return {
        "detection": {"source": "barn.mp4"},
        "yolo": {"model": "cows-seg.pt", "task": task, "tracking": tracking},
    }


def test_individuals_need_a_tracking_detector_with_a_segmentation_model():
    individuals = cow(model="herd.onnx", labels="cow")
    config = Config.model_validate(
        {"detectors": [tracked(False), tracked()], "individuals": individuals}
    )
    assert config.individuals == IndividualsConfig(
        **individuals | {"labels": ("cow",), "precision": 0.99}
    )
    for detectors in ([tracked(False)], [tracked(task="detect")]):
        with pytest.raises(ValidationError, match="tracking and a segmentation model"):
            Config.model_validate({"detectors": detectors, "individuals": individuals})


def test_an_identity_provider_has_an_address_and_places_in_camera_pictures():
    def configured(agrigate):
        individuals = cow(model="herd.onnx", providers={"agrigate": agrigate})
        config = Config.model_validate(
            {"detectors": [tracked()], "individuals": individuals}
        )
        assert config.individuals is not None
        agrigate = config.individuals.providers.agrigate
        assert agrigate is not None
        return config, agrigate

    triangle = ((0, 0), (1, 0), (0.5, 1))
    config, agrigate = configured(
        {"token": "farm-secret", "places": {"barn.mp4": {"Robot 1": triangle}}}
    )
    assert (agrigate.url, agrigate.token) == ("http://localhost:8099", "farm-secret")
    assert agrigate.places == {"barn.mp4": {"Robot 1": triangle}}
    assert "farm-secret" not in repr(config)
    with pytest.raises(ValidationError, match="farm service's URL is invalid"):
        configured({"url": "localhost:8099"})
    with pytest.raises(ValidationError):
        configured({"places": {"barn.mp4": {"Robot 1": triangle[:2]}}})

    # Where an individual comes out of a place is a point, marked beside the
    # place or alone.
    places = {"barn.mp4": {"Robot 1": triangle}}
    exits = {"barn.mp4": {"Robot 1": (0.5, 0.4)}}
    _, agrigate = configured({"places": places, "exits": exits})
    assert agrigate.exits == exits
    _, agrigate = configured({"exits": {"barn.mp4": {"Robot 2": (0.5, 0.4)}}})
    assert (agrigate.places, list(agrigate.exits["barn.mp4"])) == ({}, ["Robot 2"])
    with pytest.raises(ValidationError):
        configured({"exits": {"barn.mp4": {"Robot 2": (0.5, 0.4, 0.3)}}})
    # An earlier version marked an area there.
    _, agrigate = configured({"exits": places})
    assert agrigate.exits == places
    # "auto" enables automatic exit finding on a camera; booleans, null, and
    # other strings are rejected.
    _, agrigate = configured({"exits": {"barn.mp4": {"Robot 2": "auto"}}})
    assert agrigate.exits == {"barn.mp4": {"Robot 2": "auto"}}
    for invalid in (False, True, None, "Auto"):
        with pytest.raises(ValidationError):
            configured({"exits": {"barn.mp4": {"Robot 2": invalid}}})


def test_individuals_are_followed_without_a_model_but_a_coat_check_needs_one():
    assert IndividualsConfig(**cow(model=None)).model is None
    assert IndividualsConfig(**cow()).model == (
        "https://github.com/jh1410/koe-reid-model/releases/download/v3/"
        "koe_reid_v3_b1_lb127.onnx"
    )
    coat = {"keypoints": "keypoints.onnx", "matcher": "matcher.onnx"}
    with pytest.raises(ValidationError, match="coat check needs a model"):
        IndividualsConfig(**cow(model=None, coat=coat))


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


def test_a_coat_check_needs_both_of_its_models_as_onnx():
    coat = {"keypoints": "keypoints.onnx", "matcher": "https://example.invalid/m.onnx"}
    config = IndividualsConfig(**cow(model="herd.onnx", coat=coat))
    assert config.coat is not None
    assert config.coat.keypoints == "keypoints.onnx"
    for invalid in ({"keypoints": "keypoints.onnx"}, coat | {"matcher": "matcher.pt"}):
        with pytest.raises(ValidationError):
            IndividualsConfig(**cow(model="herd.onnx", coat=invalid))


def test_a_reader_has_a_name_its_three_models_as_onnx_and_its_numbers():
    tag = {"finder": "finder.onnx", "lines": "lines.onnx", "reader": "reader.onnx"}
    tag |= READER_RULES

    def providers(readers):
        return IndividualsConfig(**cow(providers={"readers": readers})).providers

    assert providers({}).readers == {}
    read = providers({"ear-tag": tag}).readers["ear-tag"]
    assert (read.reader, read.pattern) == ("reader.onnx", r"(\d{4})\d?")
    # Without them every read counts, in any character the model knows.
    free = providers({"ear-tag": tag | {"pattern": None, "characters": None}})
    assert free.readers["ear-tag"].pattern is None
    for invalid in (
        {key: value for key, value in tag.items() if key != "reader"},
        tag | {"reader": "reader.pt"},
        tag | {"pattern": "(\\d{4"},
        tag | {"characters": ""},
        # Its numbers come from the configuration: it has none of its own.
        {key: value for key, value in tag.items() if key != "confidence"},
    ):
        with pytest.raises(ValidationError):
            providers({"ear-tag": invalid})
    # Its name is who gave a name and starts its files: no person or place.
    for name in ("person", "agrigate", "Ear tag", ""):
        with pytest.raises(ValidationError):
            providers({name: tag})


def test_place_provider_rules_are_optional_paired_and_required_for_agrigate():
    base = cow()
    base.pop("providers", None)
    minimal = IndividualsConfig(**base)
    assert minimal.providers.departure is None
    assert minimal.providers.finding is None
    assert minimal.providers.agrigate is None

    full = cow()["providers"]
    for invalid in (
        {"departure": full["departure"]},
        {"finding": full["finding"]},
        {"agrigate": {}},
        {"agrigate": {}, "departure": full["departure"]},
        {"agrigate": {}, "finding": full["finding"]},
    ):
        with pytest.raises(ValidationError):
            IndividualsConfig(**(base | {"providers": invalid}))

    connected = IndividualsConfig(**(base | {"providers": full | {"agrigate": {}}}))
    assert connected.providers.agrigate is not None
