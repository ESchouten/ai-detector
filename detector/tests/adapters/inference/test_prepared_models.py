import os
from threading import Event

import pytest

from aidetector.adapters.inference.prepared_models import PreparedModels, content_key


class Workshop:
    """Makes models, and remembers which."""

    def __init__(self, folder):
        self.folder = folder
        self.made = []
        self.reports = []
        self.reported = Event()
        self.stop = Event()

    def models(self):
        """As every start of monitoring opens them."""

        def report(event):
            self.reports.append((event.kind, list(self.made)))
            self.reported.set()

        return PreparedModels(self.folder, report, self.stop)

    def make(self, name, error=None):
        def made(folder):
            self.made.append(name)
            (folder / "model").write_text(name)
            if error is not None:
                raise error

        return made


@pytest.fixture
def workshop(tmp_path):
    return Workshop(tmp_path / "prepared")


def test_a_needed_model_is_made_once_and_only_published_complete(workshop):
    models = workshop.models()
    with pytest.raises(RuntimeError, match="broken"):
        models.needed("a", workshop.make("a", RuntimeError("broken")))
    assert list(workshop.folder.iterdir()) == []
    for _ in range(2):
        folder = models.needed("a", workshop.make("a"))
        assert (folder / "model").read_text() == "a"
    assert workshop.made == ["a", "a"]


def test_faster_models_are_made_one_by_one_after_the_start_and_used_from_the_next(
    workshop,
):
    models = workshop.models()
    # Two detectors that share a model ask for the same one.
    for name in ("a", "b", "a"):
        assert models.faster(name, workshop.make(name)) is None
    assert workshop.made == []
    models.start()
    assert workshop.reported.wait(10)
    models.close()
    assert workshop.reports == [("models_ready", ["a", "b"])]

    models = workshop.models()
    for name in ("a", "b"):
        folder = models.faster(name, workshop.make(name))
        assert (folder / "model").read_text() == name
    models.start()
    models.close()
    assert len(workshop.made) == 2
    assert len(workshop.reports) == 1


def test_a_faster_model_can_be_made_before_monitoring_starts(workshop):
    models = workshop.models()
    assert models.faster("a", workshop.make("a"), now=True).is_dir()
    failing = workshop.make("b", OSError("disk full"))
    assert models.faster("b", failing, now=True) is None
    models.start()
    models.close()
    assert workshop.made == ["a", "b"]
    assert workshop.reports == []


@pytest.mark.parametrize("other_works", [True, False])
def test_a_model_that_fails_is_tried_again_after_a_day(workshop, caplog, other_works):
    failing = workshop.make("a", TimeoutError("took too long"))
    other = workshop.make("b", None if other_works else RuntimeError("broken"))
    models = workshop.models()
    models.faster("a", failing)
    models.faster("b", other)
    models.start()
    if other_works:
        assert workshop.reported.wait(10)
    models.close()
    assert workshop.reports == ([("models_ready", ["a", "b"])] if other_works else [])

    models = workshop.models()
    assert models.faster("a", failing, now=True) is None
    assert workshop.made == ["a", "b"]
    assert "failed less than a day ago: took too long" in caplog.text
    os.utime(workshop.folder / "a.failed", (0, 0))
    assert models.faster("a", workshop.make("a"), now=True).is_dir()
    assert not (workshop.folder / "a.failed").exists()


def test_an_attempt_that_ends_the_process_counts_as_failed(workshop):
    class Ended(BaseException):
        pass

    with pytest.raises(Ended):
        workshop.models().faster("a", workshop.make("a", Ended()), now=True)
    assert workshop.models().faster("a", workshop.make("a"), now=True) is None


def test_a_cancelled_attempt_is_repeated_at_the_next_start(workshop):
    started = Event()

    def make(folder):
        started.set()
        workshop.stop.wait(10)
        raise KeyboardInterrupt

    models = workshop.models()
    models.faster("a", make)
    models.faster("b", workshop.make("b"))
    models.start()
    assert started.wait(10)
    models.close()
    assert list(workshop.folder.iterdir()) == []
    assert workshop.made == workshop.reports == []
    assert workshop.models().faster("a", workshop.make("a"), now=True).is_dir()


def test_a_model_that_does_not_open_waits_a_day_and_is_made_again(workshop, caplog):
    models = workshop.models()
    folder = models.faster("a", workshop.make("a"), now=True)
    models.reject(folder, "made for another driver")
    assert "made for another driver" in caplog.text
    assert models.faster("a", workshop.make("a"), now=True) is None
    os.utime(workshop.folder / "a.failed", (0, 0))
    assert models.faster("a", workshop.make("again"), now=True) == folder
    assert (folder / "model").read_text() == "again"


def test_another_version_of_the_application_tries_a_failed_model_at_once(workshop):
    failing = workshop.make("a", RuntimeError("no memory\nleft"))
    for version, tries in ("0.0.1", 1), ("0.0.1", 1), ("0.0.2", 2), ("0.0.2", 2):
        models = PreparedModels(workshop.folder, version=version)
        assert models.faster("a", failing, now=True) is None
        assert len(workshop.made) == tries


def test_a_key_names_the_contents_and_what_the_model_is_made_with(tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"one")
    first = content_key({"size": 640, "gpu": "a"}, source)
    assert content_key({"gpu": "a", "size": 640}, source) == first
    assert content_key({"gpu": "b", "size": 640}, source) != first
    source.write_bytes(b"two")
    assert content_key({"size": 640, "gpu": "a"}, source) != first
