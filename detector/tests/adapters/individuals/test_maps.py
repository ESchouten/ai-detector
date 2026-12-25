"""Drawing the floor that cameras share from above."""

from dataclasses import replace
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from aidetector.adapters.individuals.maps import Maps
from aidetector.configuration.individuals import FloorConfig
from aidetector.domain.models import BoundingBox, Observation
from aidetector.individuals.views import FOCAL, HEIGHT, in_picture, on_floor
from tests.support.barn import (
    FLOOR,
    LEVEL,
    camera,
    met_on,
    picture_of,
    shown_on,
    standing,
)
from tests.support.individuals import cow

# Seconds after which a place where nobody is counts as empty.
EMPTY = 300
START = datetime(2026, 10, 1, 12)
RULES = FloorConfig(**cow()["floor"])
ONE, OTHER = "one", "other"
CAMERAS = {
    ONE: camera(tilt=35, height=3.5, x=-1, y=-1, turn=35),
    OTHER: camera(tilt=30, height=3, x=15, y=0, turn=145),
}
RED = 40, 40, 200


def painted(places):
    """A floor that is greener to the right and bluer to the front."""
    right, front = np.moveaxis(places / FLOOR, -1, 0)
    return np.stack([90 + 120 * front, 90 + 120 * right, np.full_like(right, 130)], -1)


def slatted(places):
    """The same floor with dark slits from the front to the back."""
    slit = np.sin(places[..., 0] * 5) > 0.6
    return painted(places) * np.where(slit, 0.4, 1)[..., None]


def seen(view, stands=None, missed=False, grey=False, floor=painted):
    """What a camera shows, with a red cow where one stands, which the
    detector may have missed."""
    picture = picture_of(view, floor)
    boxes = []
    if stands is not None:
        height, width = picture.shape[:2]
        [(x, y)] = in_picture(view, np.array([stands]), LEVEL) * width / 2
        x, y = round(x + width / 2), round(y + height / 2)
        if not missed:
            boxes = [BoundingBox(x - 25, y - 25, x + 25, y + 25, "cow", 0.9)]
        cv2.rectangle(picture, (x - 25, y - 25), (x + 25, y + 25), RED, cv2.FILLED)
    if grey:
        picture = np.repeat(picture[..., :1], 3, axis=2)
    return Observation(START, picture, {}, tuple(boxes))


def said(cameras, count=300, seed=0):
    """Where so many cows were on two cameras, and where both show them."""
    cows = standing(count, seed)
    places = {source: shown_on(view, cows, seed) for source, view in cameras.items()}
    one, other = cameras.values()
    return places, {(ONE, OTHER): met_on(one, other, cows, seed)}


def look(maps, cameras=CAMERAS, since=0, until=EMPTY, **shown):
    for source, view in cameras.items():
        picture = seen(view, **shown)
        for after in range(since, until, 10):
            maps.look(source, replace(picture, date=START + timedelta(seconds=after)))


def looking(cameras=CAMERAS, kept=(), **shown):
    maps = Maps(RULES, kept)
    look(maps, cameras, **shown)
    return maps


def on_map(drawn, source, place):
    """Where the map has a place on the floor, by where the camera shows that."""
    view = np.array(list(drawn.cameras[source].model_dump().values()))
    view[[FOCAL, HEIGHT]] = np.log(view[[FOCAL, HEIGHT]])
    shown = in_picture(CAMERAS[source], np.array([place], float), 0.0)
    return on_floor(view, shown, 0.0)[0][0]


def colour(drawn, picture, place):
    x, y = on_map(drawn, ONE, place) * picture.shape[1] / drawn.width
    return picture[round(y), round(x)]


@pytest.mark.parametrize("place", [(4, 3), (7, 5), (10, 3)])
def test_a_map_shows_the_floor_that_cameras_see(place):
    [(drawn, picture)] = looking().draw(*said(CAMERAS))

    assert drawn.width > drawn.height
    assert picture.shape[0] / picture.shape[1] == pytest.approx(
        drawn.height / drawn.width, abs=0.01
    )
    # Both cameras have it at the same place, in the colour that it is.
    assert on_map(drawn, ONE, place) == pytest.approx(
        on_map(drawn, OTHER, place), abs=0.4
    )
    *shown, solid = colour(drawn, picture, place)
    assert solid == 255
    assert shown == pytest.approx(painted(np.array(place)), abs=12)


def test_a_dark_barn_is_lighter_on_its_map():
    maps = looking(floor=lambda places: painted(places) / 4)

    [(_, picture)] = maps.draw(*said(CAMERAS))

    assert np.median(picture[picture[..., 3] == 255][:, :3]) == pytest.approx(
        110, abs=5
    )


def test_what_is_on_a_dull_floor_stands_out_on_its_map():
    def dull(places):
        return painted(places) * 0.8 + slatted(places) * 0.2

    [(drawn, picture)] = looking(floor=dull).draw(*said(CAMERAS))

    # In the middle of a slit, and between two.
    places = [(6.6, 5), (7.23, 5)]
    slit, beside = (colour(drawn, picture, place)[:3].mean() for place in places)
    was = np.subtract(*(dull(np.array(place)).mean() for place in places[::-1]))
    assert beside - slit > 1.2 * was


def test_slats_are_as_far_apart_where_individuals_are_smaller():
    def slats(places):
        slit = places[..., 0] % 0.17 < 0.04
        return painted(places) * np.where(slit, 0.4, 1)[..., None]

    places, met = said(CAMERAS)
    places[OTHER][:, 2] *= 0.6

    [(drawn, _)] = looking(floor=slats).draw(places, met)

    one, other = (
        np.hypot(*(on_map(drawn, source, (7.5, 4)) - on_map(drawn, source, (6.5, 4))))
        for source in CAMERAS
    )
    assert one == pytest.approx(other, 0.02)


def test_what_is_straight_may_run_out_of_the_picture():
    [(drawn, _)] = looking(floor=slatted).draw(*said(CAMERAS))

    place = 7, 5
    assert on_map(drawn, ONE, place) == pytest.approx(
        on_map(drawn, OTHER, place), abs=0.2
    )


def test_nobody_is_on_the_map_who_stood_there():
    place = 7, 5
    maps = looking(stands=place)
    look(maps, since=EMPTY, until=EMPTY + 60, stands=place, missed=True)
    look(maps, since=EMPTY + 60, until=EMPTY + 120, stands=place)
    look(maps, since=EMPTY + 120, until=2 * EMPTY + 120, stands=(4, 3))

    [(drawn, picture)] = maps.draw(*said(CAMERAS))

    *shown, solid = colour(drawn, picture, place)
    assert solid == 255
    assert shown == pytest.approx(painted(np.array(place)), abs=12)


def test_a_map_stays_as_it_is_while_it_is_right():
    maps = looking()
    [(first, _)] = maps.draw(*said(CAMERAS))

    [(second, _)] = maps.draw(*said(CAMERAS, seed=1))

    assert second == first


def test_a_map_is_made_better_with_many_more_places():
    maps = looking()
    [(first, _)] = maps.draw(*said(CAMERAS, count=60))

    [(second, _)] = maps.draw(*said(CAMERAS, count=300))

    assert second.places > 2 * first.places
    assert second.cameras != first.cameras


@pytest.mark.parametrize("turned", [0, 180])
def test_a_map_that_is_made_anew_is_not_upside_down(turned):
    maps = looking()
    [(first, picture)] = maps.draw(*said(CAMERAS, count=60))
    for view in first.cameras.values():
        view.turn += np.radians(turned)
        if turned:
            view.x, view.y = first.width - view.x, first.height - view.y

    [(second, _)] = looking(kept=[(first, picture)]).draw(*said(CAMERAS, count=300))

    assert second.cameras != first.cameras
    for source, view in second.cameras.items():
        assert np.cos(view.turn - first.cameras[source].turn) > 0.9


def test_the_map_of_a_camera_that_was_moved_is_made_anew():
    maps = looking()
    [(first, _)] = maps.draw(*said(CAMERAS))
    moved = CAMERAS | {OTHER: camera(tilt=30, height=3, x=14, y=10, turn=-140)}

    maps.forget(ONE, OTHER)
    look(maps, moved)
    [(second, _)] = maps.draw(*said(moved))

    assert second.cameras != first.cameras


def test_cameras_that_do_not_agree_have_no_map():
    places, met = said(CAMERAS)
    rows = met[ONE, OTHER]
    rows[:, 3:] = np.random.default_rng(0).permutation(rows[:, 3:])

    assert list(looking().draw(places, met)) == []


def test_there_is_no_map_before_every_camera_was_seen_in_colour():
    maps = looking({ONE: CAMERAS[ONE]})
    look(maps, {OTHER: CAMERAS[OTHER]}, grey=True)

    assert list(maps.draw(*said(CAMERAS))) == []


def test_what_an_earlier_run_drew_stays_where_somebody_stands_now():
    place = 7, 5
    kept = list(looking().draw(*said(CAMERAS)))

    [(drawn, picture)] = looking(kept=kept, stands=place).draw(*said(CAMERAS))

    assert drawn == kept[0][0]
    assert colour(drawn, picture, place) == pytest.approx(
        [*painted(np.array(place)), 255], abs=12
    )


def test_a_map_of_more_cameras_stays_until_the_others_are_heard_of():
    """After a start at night, two of three cameras may show enough first."""
    third = "third"
    maps = looking(CAMERAS | {third: camera(tilt=30, x=7, y=11, turn=-90)})
    places, met = said(CAMERAS)
    cows = standing(300)
    view = camera(tilt=30, x=7, y=11, turn=-90)
    places[third] = shown_on(view, cows)
    met[ONE, third] = met_on(CAMERAS[ONE], view, cows)
    [(whole, picture)] = maps.draw(places, met)
    assert len(whole.cameras) == 3

    again = looking(kept=[(whole, picture)])
    assert list(again.draw(*said(CAMERAS))) == []

    # Until one of those two no longer sees that floor.
    again.forget(ONE, third)
    look(again)
    [(drawn, _)] = again.draw(*said(CAMERAS))
    assert drawn.cameras.keys() == {ONE, OTHER}


def test_kept_map_pictures_stay_compressed_in_memory():
    kept = list(looking().draw(*said(CAMERAS)))
    raw_bytes = kept[0][1].nbytes
    maps = looking(kept=kept)
    # Stored lossless WebP bytes are dramatically smaller than raw BGRA arrays.
    assert len(maps._kept[0][1]) < raw_bytes // 5
    [(drawn, picture)] = maps.draw(*said(CAMERAS))
    assert drawn == kept[0][0]
    assert picture.shape == kept[0][1].shape
