"""Reading the name that an individual carries, off its pictures."""

import cv2

from aidetector.adapters.individuals import reading as reading_module
from aidetector.contract.individuals import ReadsFile
from tests.adapters.individuals.helpers import (
    OTHER,
    PLACES,
    SOURCE,
    Robot,
    at_robot,
    called,
    follower_of,
    picture,
    provided,
    readers_of,
    register_of,
    say,
    watch,
    who,
)

WHITE, GREY = (255, 255, 255), (190, 190, 190)
# A cow, with the number on her tag in the corner of her box.
COW, TAG = (60, 40, 260, 200), (70, 50, 130, 70)
# Beside her box, as when a model outlines her head and her body apart.
BODY = (264, 40, 316, 200)
# How far the tag moves, which is 20 high.
LOWER = 12


def tagged(
    follower,
    seconds,
    colour=WHITE,
    tag=TAG,
    outline=None,
    beside=(),
    source=SOURCE,
    still=False,
):
    """Observe a cow with a tag once a second, letting the models finish. Her
    tag is a little lower on every other picture that is read, unless it hangs
    `still`."""
    x1, y1, x2, y2 = tag
    around = () if outline is None else (outline,)
    for second in seconds:
        seen = picture(second, [(1, "412", COW, *around), *beside])
        lower = 0 if still else LOWER * (second // 2 % 2 == 0)
        seen.image[y1 + lower : y2 + lower, x1:x2] = colour
        follower.observe(source, seen)
        follower.flush()


def read(register, individual, reader="ear-tag"):
    """What a reader kept for a sighting, with its pictures by what follows
    `read-<reader>-` in their names."""
    folder = register.sightings.directory / individual.sighting
    try:
        reads = ReadsFile.model_validate_json((folder / "reads.json").read_text())
    except FileNotFoundError:
        return None, []
    start = f"read-{reader}-"
    pictures = sorted(path.name[len(start) :] for path in folder.glob(f"{start}*"))
    return reads.readers[reader], pictures


def test_the_number_on_a_tracks_tag_is_its_name_once_two_pictures_agree(tmp_path):
    register = register_of(tmp_path)
    readers = readers_of(tmp_path, "5359")
    follower = follower_of(register, readers=readers)
    # Saved after 4 seconds, before her tag is seen.
    watch(follower, 5, [(1, "412", COW)])
    tagged(follower, range(5, 7))
    once = who(follower, 1)
    assert once is not None and once.name is None
    kept, shown = read(register, once)
    assert (kept.name, kept.box, shown) == (None, None, ["1.jpg"])
    assert [(crop.read, crop.confidence > 0.9) for crop in kept.crops] == [
        ("5359", True)
    ]

    # Two seconds on it is read again, and is her name, with the picture it
    # was read from: her box, in which `box` is the word.
    tagged(follower, range(7, 9))
    twice = who(follower, 1)
    assert twice is not None
    assert (twice.name, twice.recognised) == ("5359", True)
    kept, shown = read(register, twice)
    assert shown == ["1.jpg", "2.jpg", "found.jpg", "picture.jpg"]
    assert (kept.name, kept.box) == ("5359", (7, 7, 85, 33))
    folder = register.sightings.directory / twice.sighting
    assert cv2.imread(str(folder / "read-ear-tag-picture.jpg")).shape[:2] == (160, 200)
    word = cv2.imread(str(folder / "read-ear-tag-found.jpg"))
    assert word.shape[:2] == (48, 144)
    assert word[24, 61].min() > 240
    # The sighting it was read from is kept under it, as read from her tag.
    assert provided(register, "ear-tag") == {twice.sighting: "5359"}

    # A person who names her otherwise is believed above the reader.
    say(register, {twice.sighting: "412"})
    assert called(follower, 1) == "412"
    follower.flush()
    assert provided(register, "ear-tag") == {}


def test_a_name_that_is_read_before_a_track_is_saved_is_its_name_from_then_on(tmp_path):
    register = register_of(tmp_path)
    follower = follower_of(register, readers=readers_of(tmp_path, "5359"))
    # Read at 0 and 2 seconds, and saved at 4.
    tagged(follower, range(4))
    assert follower.identity(SOURCE, 1) is None
    watch(follower, range(4, 7), [(1, "412", COW)])
    assert called(follower, 1) == "5359"


def test_what_never_moves_is_read_once_and_nobodys_name(tmp_path):
    register = register_of(tmp_path)
    follower = follower_of(register, readers=readers_of(tmp_path, "5359"))
    # Such as the year, which the camera writes in its picture.
    tagged(follower, range(20), still=True)
    unnamed = who(follower, 1)
    assert unnamed is not None and unnamed.name is None
    # Nor is it read again.
    kept, shown = read(register, unnamed)
    assert ([crop.read for crop in kept.crops], shown) == (["5359"], ["1.jpg"])


def test_a_tag_between_a_head_and_a_body_names_both(tmp_path):
    register = register_of(tmp_path)
    readers = readers_of(tmp_path, "5359", {"ear-tag": {"length_max": 13}})
    follower = follower_of(register, readers=readers)
    # Together 256 long, and the word is 20 high.
    tagged(follower, range(8), tag=(230, 50, 290, 70), beside=[(2, "412", BODY)])
    assert [called(follower, 1), called(follower, 2)] == ["5359", "5359"]


def test_a_reader_that_reads_another_name_than_the_robot_gave_is_believed(tmp_path):
    register = register_of(tmp_path)
    readers = readers_of(tmp_path, "5359")
    follower = at_robot(register, Robot((0, "412", "visit_ended")), readers=readers)
    x1, y1, x2, y2 = PLACES[0]
    watch(follower, range(1, 4), [(1, "412", PLACES[0])])
    watch(follower, range(4, 6), [(1, "412", PLACES[1])])
    assert called(follower, 1) == "412"
    tagged(follower, range(6, 14))
    assert called(follower, 1) == "5359"
    follower.close()
    # What was kept under the robot's word is not hers.
    assert provided(register) == {}
    assert set(provided(register, "ear-tag").values()) == {"5359"}


def test_what_the_reader_is_not_sure_of_is_kept_but_names_nobody(tmp_path):
    register = register_of(tmp_path)
    readers = readers_of(tmp_path, "5359")
    follower = follower_of(register, readers=readers)
    watch(follower, 5, [(1, "412", COW)])
    tagged(follower, range(5, 12), GREY)
    unsure = who(follower, 1)
    assert unsure is not None and unsure.name is None
    kept, shown = read(register, unsure)
    assert (kept.name, shown) == (None, ["1.jpg"])
    assert [(crop.read, crop.confidence < 0.9) for crop in kept.crops] == [
        ("5359", True)
    ]


def test_what_does_not_match_a_readers_pattern_names_nobody(tmp_path):
    # Two readers are shown the same pictures: one takes any read, the other
    # only two letters and two digits.
    rules = {"number": {"pattern": None}, "plate": {"pattern": "[a-z]{2}\\d{2}"}}
    register = register_of(tmp_path)
    readers = readers_of(tmp_path, "5359", rules)
    follower = follower_of(register, readers=readers)
    tagged(follower, range(12))
    seen = who(follower, 1)
    assert seen is not None and seen.name == "5359"
    # Each keeps what it read under its own name, and names under it.
    number, shown = read(register, seen, "number")
    assert number.name == "5359" and "found.jpg" in shown
    plate, shown = read(register, seen, "plate")
    assert plate.name is None and "found.jpg" not in shown
    assert {crop.read for crop in plate.crops} == {"5359"}
    assert provided(register, "number") == {seen.sighting: "5359"}
    assert provided(register, "plate") == {}


def test_what_is_read_is_written_now_and_then_and_only_the_tallest_kept(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(reading_module, "KEEPING", 4)
    register = register_of(tmp_path)
    readers = readers_of(tmp_path, "5359", {"ear-tag": {"kept_max": 3}})
    follower = follower_of(register, readers=readers)
    tagged(follower, range(14), GREY)
    # Read at 5, 7, 9, 11 and 13 seconds; written at 5, 9 and 13.
    kept, shown = read(register, who(follower, 1))
    assert (len(kept.crops), shown) == (3, ["1.jpg", "2.jpg", "3.jpg"])


def test_the_log_tells_how_high_the_words_stand_that_are_too_low_to_read(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(reading_module, "TELLING", 4)
    follower = follower_of(register_of(tmp_path), readers=readers_of(tmp_path, "5359"))
    # Her tag is 5 px high at first, as a camera's small stream shows it.
    with caplog.at_level("INFO", reading_module.__name__):
        tagged(follower, range(10), tag=(70, 50, 90, 55))
        tagged(follower, range(10, 20))
    small, *_, large = (record.getMessage() for record in caplog.records)
    assert f"on camera {SOURCE}: 2 look(s) at who is there; 2 word(s)" in small
    assert small.endswith("the highest 5 px (10 needed); 0 name(s) read")
    assert large.endswith("the highest 20 px (10 needed); 1 name(s) read")


def test_a_word_is_read_when_it_hangs_on_one_individual(tmp_path):
    x1, y1, x2, y2 = COW
    middle = (x1 + x2) // 2
    right = ((middle, y1), (x2, y1), (x2, y2), (middle, y2))
    neighbour = [(2, "233", (160, 40, 300, 200))]
    for number, (how, name) in enumerate(
        (
            # Her outline is the right half of her box; the word is far off in
            # the left. Then just outside her box, within twice its height.
            ({"outline": right}, None),
            ({"tag": (10, 50, 56, 66)}, "5359"),
            # A neighbour stands half before her, over the word, and then
            # further from it.
            ({"tag": (165, 50, 225, 70), "beside": neighbour}, None),
            ({"beside": neighbour}, "5359"),
        )
    ):
        register = register_of(tmp_path / str(number))
        readers = readers_of(tmp_path / str(number), "5359")
        follower = follower_of(register, readers=readers)
        # Covered so, they are saved after 15 seconds.
        tagged(follower, range(22), **how)
        seen = who(follower, 1)
        assert seen is not None
        kept, _ = read(register, seen)
        assert (seen.name, kept is None) == (name, name is None)
        if "beside" in how:
            assert called(follower, 2) is None


def test_with_a_herd_a_read_names_the_animal_that_carries_it(tmp_path):
    for herd, name in ({"5359": "45"}, "45"), ({"5358": "44"}, None):
        register = register_of(tmp_path / str(name))
        readers = readers_of(tmp_path / str(name), "5359", carrier=herd.get)
        follower = follower_of(register, readers=readers)
        tagged(follower, range(10))
        seen = who(follower, 1)
        kept, _ = read(register, seen)
        assert (seen.name, kept.name) == (name, name)
        assert {crop.read for crop in kept.crops} == {"5359"}


def test_a_reader_reads_only_the_cameras_it_is_given(tmp_path):
    register = register_of(tmp_path, recognising=False)
    follower = follower_of(register, readers=readers_of(tmp_path, "5359"))
    for source in SOURCE, OTHER:
        tagged(follower, range(10), source=source)
    assert [called(follower, 1), called(follower, 1, OTHER)] == ["5359", None]


def test_a_reader_reads_the_picture_as_the_camera_gave_it(tmp_path):
    register = register_of(tmp_path)
    readers = readers_of(tmp_path, "5359")
    follower = follower_of(register, readers=readers)
    # The cow is followed in a shrunk picture, which shows no tag; the
    # picture the camera gave, twice as large, does.
    x1, y1, x2, y2 = (2 * side for side in TAG)
    for second in range(8):
        seen = picture(second, [(1, "412", COW)])
        original = cv2.resize(seen.image, None, fx=2, fy=2)
        lower = 2 * LOWER * (second // 2 % 2)
        original[y1 + lower : y2 + lower, x1:x2] = WHITE
        follower.observe(SOURCE, seen, original)
        follower.flush()
    named = who(follower, 1)
    assert named is not None and named.name == "5359"
    # What is kept of the read is of that picture: her box in it, and in
    # that the word.
    kept, _ = read(register, named)
    assert kept.box == (14, 14, 170, 66)
    folder = register.sightings.directory / named.sighting
    assert cv2.imread(str(folder / "read-ear-tag-picture.jpg")).shape[:2] == (320, 400)


def test_without_a_model_a_read_names_all_the_same(tmp_path):
    register = register_of(tmp_path, recognising=False)
    readers = readers_of(tmp_path, "5359")
    follower = follower_of(register, readers=readers)
    tagged(follower, range(10))
    assert called(follower, 1) == "5359"
