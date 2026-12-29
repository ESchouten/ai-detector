from dataclasses import replace

import cv2
import numpy as np
import onnx
import pytest

from aidetector.adapters.individuals.readers import (
    Reading,
    Readings,
    TextReader,
    wearers,
)
from aidetector.configuration.individuals import ReaderConfig
from aidetector.domain.models import BoundingBox
from tests.support.individuals import READER_RULES
from tests.support.onnx_model import light_words, write_reader_model

WHITE, GREY = (255, 255, 255), (190, 190, 190)
RED = (0, 0, 255)


def picture(*words, colour=WHITE, width=320, height=240):
    """A red individual with light words at (x1, y1, x2, y2)."""
    image = np.full((height, width, 3), RED, np.uint8)
    for x1, y1, x2, y2 in words:
        image[y1:y2, x1:x2] = colour
    return image


def tilted(word, degrees, width=320, height=240):
    """A picture with a word that hangs turned about its middle; its right
    quarter is grey, so the cut-out shows which way round it was read."""
    x1, y1, x2, y2 = word
    image = picture(word, width=width, height=height)
    image[y1:y2, x2 - (x2 - x1) // 4 : x2] = GREY
    turn = cv2.getRotationMatrix2D(((x1 + x2) / 2, (y1 + y2) / 2), degrees, 1)
    return cv2.warpAffine(image, turn, (width, height), borderValue=RED)


def text_reader(tmp_path, text="5359", carrier=str, **changes):
    model = write_reader_model(tmp_path, text)
    rules = ReaderConfig(finder="words.pt", reader=model, **READER_RULES | changes)
    return TextReader(rules, light_words, model, carrier)


def read(reader, image):
    return [reader.read(image, found) for found in reader.found(image)]


def test_a_word_is_read_where_it_is_found(tmp_path):
    reader = text_reader(tmp_path)

    [word] = read(reader, picture((100, 60, 160, 80)))

    # With a little around it, as the model is shown words, and more beyond
    # its end, where the finder may have left a character out.
    assert word.box == (97, 57, 175, 83)
    assert word.height == 20
    assert (word.text, word.confidence) == ("5359", pytest.approx(1, abs=0.02))
    # Cut out at the model's height, in its own proportions.
    assert word.crop.shape == (48, 144, 3)
    assert (word.crop[24, 61] == WHITE).all()
    assert (word.crop[1, 61] == RED).all()
    assert (word.crop[24, 130] == RED).all()


def test_a_word_that_hangs_tilted_is_cut_out_upright(tmp_path):
    reader = text_reader(tmp_path)

    for degrees in (30, -30, 80, -80):
        [word] = read(reader, tilted((100, 100, 180, 120), degrees))

        assert word.height == pytest.approx(20, abs=2)
        assert word.crop.shape[1] == pytest.approx(48 * 98 / 26, abs=6)
        # Read from left to right as it hangs, never upside down: the grey
        # end of the word, on its right before it was turned, stays right.
        white, grey = word.crop[24, 40], word.crop[24, 135]
        assert white.min() > 240 and 170 < grey.min() < 210


def test_the_reader_is_less_sure_of_a_word_it_can_hardly_read(tmp_path):
    reader = text_reader(tmp_path)

    [word] = read(reader, picture((100, 60, 160, 80), colour=GREY))

    assert word.text == "5359"
    assert 0.5 < word.confidence < 0.9
    assert reader.name(word) is None


def test_every_word_in_a_picture_is_found_and_twice_the_same_character_read(
    tmp_path,
):
    reader = text_reader(tmp_path, "2330")

    words = read(reader, picture((20, 30, 80, 50), (200, 150, 290, 180)))

    assert sorted(word.box[:2] for word in words) == [(17, 27), (195, 145)]
    assert {word.text for word in words} == {"2330"}


def test_words_too_small_to_read_and_pictures_without_words_give_nothing(tmp_path):
    reader = text_reader(tmp_path)
    low = READER_RULES["height_min"] - 1

    [found] = reader.found(picture((100, 60, 160, 60 + low)))
    assert not reader.readable(found)
    assert reader.found(picture()) == []


def test_a_reader_without_its_characters_is_refused(tmp_path):
    model = write_reader_model(tmp_path)
    graph = onnx.load(model)
    del graph.metadata_props[:]
    onnx.save(graph, model)

    with pytest.raises(ValueError, match="characters"):
        TextReader(
            ReaderConfig(finder="words.pt", reader=model, **READER_RULES),
            light_words,
            model,
        )


def reading(text, sure, middle=(20.0, 8.0), height=12.0):
    crop = np.zeros((48, 120, 3), np.uint8)
    return Reading((0, 0, 40, 16), middle, height, crop, text, sure)


def test_the_name_is_the_part_of_a_read_that_the_pattern_marks(tmp_path):
    reader = text_reader(tmp_path)

    # The small check digit after a number is read with it and not surely.
    assert reader.name(reading("53596", (0.99, 0.95, 0.99, 0.99, 0.1))) == (
        "5359",
        0.95,
    )
    assert reader.name(reading("5359", (0.99, 0.89, 0.99, 0.99))) is None
    assert reader.name(reading("535", (0.99, 0.99, 0.99))) is None
    assert reader.name(reading("NL5359", (0.99,) * 6)) is None
    assert reader.name(reading("", ())) is None


def test_without_a_pattern_the_whole_of_a_read_is_the_name(tmp_path):
    reader = text_reader(tmp_path, pattern=None)

    assert reader.name(reading("ab59", (0.99, 0.95, 0.99, 0.99))) == ("ab59", 0.95)
    assert reader.name(reading("ab59", (0.99, 0.5, 0.99, 0.99))) is None
    assert reader.name(reading("", ())) is None


def test_a_read_names_who_carries_it_and_nobody_when_nobody_does(tmp_path):
    herd = {"5359": "45"}
    reader = text_reader(tmp_path, carrier=herd.get)

    assert reader.name(reading("5359", (0.99,) * 4)) == ("45", 0.99)
    assert reader.name(reading("5358", (0.99,) * 4)) is None


def test_a_name_needs_enough_pictures_however_often_one_picture_shows_it(tmp_path):
    reader = text_reader(tmp_path)
    image = np.zeros((60, 60, 3), np.uint8)
    weak = reading("5359", (0.91, 0.91, 0.91, 0.91))
    strong = reading("53596", (0.99, 0.99, 0.99, 0.99, 0.10), height=20.0)
    readings = Readings()

    # Twice on one picture counts once, with the surer reading of the name.
    readings.add([weak, strong], image, reader)
    assert readings.name is None
    assert readings.sure["5359"].times == 1
    assert readings.sure["5359"].reading is strong

    # Nor does one more picture on which it has hardly moved.
    readings.add([weak], image, reader)
    assert readings.name is None

    moved = replace(weak, middle=(20.0, 14.0))
    readings.add([moved], image, reader)
    assert readings.name == "5359"
    assert readings.sure["5359"].times == 2
    assert readings.sure["5359"].reading is strong
    # The tallest words first.
    assert readings.words == [strong, weak, weak, moved]


def test_the_name_read_on_most_pictures_stands(tmp_path):
    reader = text_reader(tmp_path)
    image = np.zeros((60, 60, 3), np.uint8)
    readings = Readings()

    for index, text in enumerate(("5359", "5859", "5359", "5859", "5359")):
        read = reading(text, (0.95,) * 4, middle=(10.0 * index, 8.0))
        readings.add([read], image, reader)

    assert readings.name == "5359"


def individual(x1, y1, x2, y2, outline=()):
    return BoundingBox(x1, y1, x2, y2, "cow", 0.9, 1, outline)


def wearing(found, everyone, **rules):
    files = {"finder": "words.pt", "reader": "reader.onnx"}
    return wearers(found, everyone, ReaderConfig(**files | READER_RULES | rules))


def outlined(x1, y1, x2, y2):
    corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    return individual(x1, y1, x2, y2, corners)


def test_a_word_hangs_on_the_individual_whose_outline_it_is_within_or_near(
    tmp_path,
):
    reader = text_reader(tmp_path)
    cow = outlined(100, 40, 200, 140)
    [within] = reader.found(picture((120, 60, 180, 80)))
    [below] = reader.found(picture((120, 160, 180, 180)))
    [far] = reader.found(picture((120, 200, 180, 220)))

    assert wearing(within, [cow]) == [cow]
    # Its middle is 30 below the outline, and it is 20 high.
    assert wearing(below, [cow]) == [cow]
    assert wearing(below, [cow], reach=1) == []
    assert wearing(far, [cow]) == []
    assert wearing(within, []) == []
    # Without an outline her box is her outline.
    plain = individual(100, 40, 200, 140)
    assert wearing(within, [plain]) == [plain]
    assert wearing(below, [plain]) == [plain]
    assert wearing(far, [plain]) == []


def test_a_word_hangs_on_the_nearest_individual_when_the_next_is_far_enough(
    tmp_path,
):
    reader = text_reader(tmp_path)
    # 20 high, its middle at (150, 70): 30 within the cow's outline.
    [found] = reader.found(picture((120, 60, 180, 80)))
    cow = outlined(100, 40, 200, 140)
    # A neighbour whose outline the word is 10 outside: 40 further, twice its height.
    near = outlined(160, 40, 300, 140)
    # One a little further off, and one that holds the word as deep as the cow does.
    next_to = individual(165, 40, 300, 140, ((165, 40), (300, 40), (300, 140)))
    same = outlined(120, 40, 220, 140)
    # One whose outline is far from it, with the word in a corner of her box.
    over = individual(140, 40, 300, 200, ((240, 100), (300, 100), (300, 200)))

    assert wearing(found, [cow, near]) == []
    assert wearing(found, [near, cow], reach=1) == [cow]
    assert wearing(found, [cow, next_to]) == [cow]
    assert wearing(found, [cow, same], reach=0) == []
    assert wearing(found, [over, cow]) == [cow]


def test_a_word_hangs_on_a_head_and_a_body_that_are_together_as_long_as_one(tmp_path):
    reader = text_reader(tmp_path)
    [found] = reader.found(picture((120, 60, 180, 80)))
    # 200 long together, ten times the height of the word between them.
    head, body = outlined(40, 40, 140, 140), outlined(160, 40, 240, 140)

    assert wearing(found, [head, body], length_max=10) == [head, body]
    assert wearing(found, [head, body], length_max=9) == []
