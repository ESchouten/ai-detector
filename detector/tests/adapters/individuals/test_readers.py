import numpy as np
import pytest

from aidetector.adapters.individuals import readers as readers_module
from aidetector.adapters.individuals.readers import Reading, TextReader
from aidetector.configuration import ReaderConfig
from tests.support.individuals import READER_RULES
from tests.support.onnx_model import write_reader_models

WHITE, GREY = (255, 255, 255), (190, 190, 190)


def picture(tag, colour=WHITE, width=90, height=90):
    """A red individual with a tag at (x1, y1, x2, y2)."""
    image = np.full((height, width, 3), (0, 0, 255), np.uint8)
    x1, y1, x2, y2 = tag
    image[y1:y2, x1:x2] = colour
    return image


def rules(finder, lines, reader, **changes):
    settings = READER_RULES | changes
    return ReaderConfig(finder=finder, lines=lines, reader=reader, **settings)


def tag_reader(tmp_path, text="5359", **changes):
    models = write_reader_models(tmp_path, text)
    return TextReader(rules(*models, **changes), *models)


def test_a_tags_number_is_read_where_the_tag_is_found(tmp_path):
    reader = tag_reader(tmp_path)

    [tag] = reader.read(picture((20, 30, 50, 80)))

    assert tag.box == (20, 30, 50, 80)
    assert (tag.text, tag.confidence) == ("5359", pytest.approx(1, abs=0.02))
    # Its pixels come with a margin, so a tilted tag is whole.
    assert tag.crop.shape[:2] == (50 + 2 * 8, 30 + 2 * 4)
    assert (tag.crop[25, 15] == WHITE).all()


def test_the_reader_is_less_sure_of_a_number_it_can_hardly_read(tmp_path):
    reader = tag_reader(tmp_path)

    [tag] = reader.read(picture((20, 30, 50, 80), GREY))

    assert tag.text == "5359"
    assert 0.5 < tag.confidence < 0.9


def test_a_picture_larger_than_the_finder_takes_is_shrunk_to_fit(tmp_path):
    reader = tag_reader(tmp_path)

    [tag] = reader.read(picture((40, 60, 100, 160), width=540, height=576))

    assert tag.box == (40, 60, 100, 160)
    assert tag.text == "5359"


def test_tags_too_small_to_read_and_pictures_without_a_tag_give_nothing(tmp_path):
    reader = tag_reader(tmp_path)

    assert reader.read(picture((20, 30, 50, 30 + READER_RULES["height_min"] - 1))) == []
    assert reader.read(picture((0, 0, 0, 0))) == []


def test_a_reader_without_a_charset_is_refused(tmp_path):
    finder, lines, _ = write_reader_models(tmp_path)

    with pytest.raises(ValueError, match="charset"):
        TextReader(rules(finder, lines, lines), finder, lines, lines)


def test_a_reader_reads_only_the_characters_it_may(tmp_path):
    # The model knows letters too, and sees "ab59" on every line.
    [letters] = tag_reader(tmp_path, "ab59", characters=None).read(
        picture((20, 30, 50, 80))
    )
    [digits] = tag_reader(tmp_path, "ab59").read(picture((20, 30, 50, 80)))

    assert letters.text == "ab59"
    assert digits.text != "ab59" and (not digits.text or digits.text.isdigit())
    with pytest.raises(ValueError, match="does not know x"):
        tag_reader(tmp_path, characters="0x")


# Light yellow: the tiny finder takes it for white, and it is a tag's yellow.
YELLOW_TAG = (190, 255, 255)


def _yellow_reader(tmp_path, herd, **changes):
    finder, _, reader = write_reader_models(tmp_path, "5359")
    rules = ReaderConfig(
        **{
            **READER_RULES,
            "finder": finder,
            "reader": reader,
            "herd": True,
            "reads_min": 3,
            **changes,
        }
    )
    return TextReader(rules, finder, None, reader, herd.get, lambda: herd)


def _field(colour=YELLOW_TAG):
    picture = np.full((240, 320, 3), (60, 90, 40), np.uint8)
    picture[100:160, 120:200] = colour
    return picture


def test_a_yellow_tag_is_straightened_and_read_clearly_and_uniquely(tmp_path):
    reader = _yellow_reader(tmp_path, {"5359": "45", "2467": "12"})
    [reading] = reader.read(_field())
    assert reading.text == "5359"
    assert reading.clear and reading.unique
    assert reading.box == (120, 100, 200, 160)


def test_a_find_that_is_not_yellow_is_no_tag(tmp_path):
    reader = _yellow_reader(tmp_path, {"5359": "45"})
    assert reader.read(_field((255, 255, 255))) == []


def test_a_read_of_no_animal_is_not_unique(tmp_path):
    reader = _yellow_reader(tmp_path, {"2467": "12"})
    [reading] = reader.read(_field())
    assert reading.text == "5359" and not reading.unique


def _likely(tag, sure, characters="0123456789", end=0.99):
    """Likelihoods of each position: the tag's character as sure as given,
    the rest spread, then the end mark."""
    likely = np.full((len(tag) + 1, len(characters) + 1), 0.0)
    for position, character in enumerate(tag):
        likely[position] = (1 - sure[position]) / len(characters)
        likely[position, 1 + characters.index(character)] = sure[position]
    likely[len(tag)] = (1 - end) / len(characters)
    likely[len(tag), 0] = end
    return likely


def test_the_herds_number_that_fits_far_best_is_taken_for_an_unsure_read():
    tags = readers_module._Tags(lambda: {"5359": "45", "2467": "12"}, "0123456789")
    tags.known()
    fits = tags.fit(_likely("5359", (0.6, 0.6, 0.6, 0.6)))
    assert readers_module._best_fit(tags, fits) == ("5359", pytest.approx(fits[0]))


def test_two_numbers_that_fit_alike_are_neither():
    tags = readers_module._Tags(lambda: {"5359": "45", "5358": "12"}, "0123456789")
    tags.known()
    # Its last digit is anything: 5359 and 5358 fit as well.
    fits = tags.fit(_likely("5359", (0.99, 0.99, 0.99, 0.1)))
    assert readers_module._best_fit(tags, fits) is None


def test_sure_digits_that_fit_one_animal_only_are_unique():
    herd = {"5359": "45", "5859": "12", "2467": "7"}
    tags = readers_module._Tags(lambda: herd, "0123456789")
    tags.known()
    # Sure of all four, but a 3 and an 8 may be taken for one another.
    assert not tags.unique("5359", _likely("5359", (1.0, 1.0, 1.0, 1.0)))
    tags = readers_module._Tags(lambda: {"5359": "45", "2467": "7"}, "0123456789")
    tags.known()
    assert tags.unique("5359", _likely("5359", (1.0, 1.0, 0.5, 1.0)))
    # Not sure of the first digit: 2359 would fit as well.
    tags = readers_module._Tags(lambda: {"5359": "45", "2359": "7"}, "0123456789")
    tags.known()
    assert not tags.unique("5359", _likely("5359", (0.5, 1.0, 1.0, 1.0)))


def _yellow_rules(**changes):
    return ReaderConfig(
        **{
            **READER_RULES,
            "finder": "f.onnx",
            "reader": "r.onnx",
            "reads_min": 3,
            "herd": True,
            **changes,
        }
    )


def _add(readings, text, clear=True, unique=False, herd=None):
    crop = np.zeros((20, 20, 3), np.uint8)
    reading = Reading((0, 0, 20, 20), crop, text, (0.95,) * 4, clear, unique)
    readings.add([reading], crop, _yellow_rules(), herd)


def test_reading_yellow_tags_two_reads_name_her_when_one_was_clear():
    herd = {"5359": "45"}.get
    readings = readers_module.Readings()
    _add(readings, "5359", clear=False, herd=herd)
    assert readings.name is None
    _add(readings, "5359", clear=True, herd=herd)
    assert readings.name == "45"


def test_reading_yellow_tags_two_reads_through_the_herd_only_do_not():
    herd = {"5359": "45"}.get
    readings = readers_module.Readings()
    for _ in range(2):
        _add(readings, "5359", clear=False, herd=herd)
    assert readings.name is None
    _add(readings, "5359", clear=False, herd=herd)
    assert readings.name == "45"


def test_reading_yellow_tags_one_unique_read_names_her():
    readings = readers_module.Readings()
    _add(readings, "5359", unique=True, herd={"5359": "45"}.get)
    assert readings.name == "45"


def test_without_the_herd_a_name_needs_all_its_reads():
    readings = readers_module.Readings()
    for _ in range(2):
        _add(readings, "5359", unique=True)
    assert readings.name is None
    _add(readings, "5359")
    assert readings.name == "5359"
