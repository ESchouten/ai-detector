"""How individuals are followed and told apart: everything here depends on what
they are, and an identity preset gives it as a whole. What depends on the
installation is with its cameras and providers."""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import Field, field_validator

from aidetector.configuration.common import (
    CheckpointFile,
    ConfigModel,
    Duration,
    Id,
    NonEmptyString,
    OnnxFile,
    PositiveDuration,
    PositiveInt,
    PresetConfig,
    Probability,
    ReaderName,
    one_or_more,
)


class FloorConfig(ConfigModel):
    """When tracks on two cameras that both see the same floor show the same
    individual: they are at the same places there, and look alike. Where that
    floor lies in the two pictures is found from the tracks that look most
    alike."""

    near_max: Annotated[float, Field(gt=0)] = Field(
        description="How far from the one a track on the other camera may be "
        "to be at the same place, in sizes of its box: the square root of its "
        "area."
    )
    sure_min: Annotated[float, Field(gt=0)] = Field(
        description="How sure it must be that two tracks are the same "
        "individual, and how much surer than of anyone else either may be. "
        "One place where they are together adds at most 2, and what they look "
        "like at most 6."
    )
    size: Annotated[float, Field(gt=0)] = Field(
        description="How large an individual is on a camera's picture, in "
        "metres: the square root of the area of its box. The map of the floor "
        "is drawn to this scale."
    )


class ReaderConfig(ConfigModel):
    """Read the name an individual carries on itself in characters, such as
    the number on the tag it wears, which is then its name."""

    finder: CheckpointFile = Field(
        description="Text detector of Ultralytics that finds the words in a "
        "camera's picture, such as yolo26m-text.pt, as a path or an http(s) URL "
        "ending in .pt."
    )
    reader: OnnxFile = Field(
        description="Recognition model of PP-OCR that reads a word, such as "
        "PP-OCRv6_medium_rec.onnx, as a path or an http(s) URL ending in .onnx."
    )
    size: PositiveInt = Field(
        description="Pixels of its longer side at which a picture is shown to "
        "the finder."
    )
    pattern: NonEmptyString | None = Field(
        default=None,
        description="Regular expression that the whole of a read has to match "
        "to count; its first group, when it has one, is the name, so "
        "(\\d{4})\\d? takes four digits and leaves out a check digit after "
        "them. Every read counts unless given.",
    )
    interval: Duration = Field(
        description="Seconds between two looks at a camera's picture."
    )
    height_min: PositiveInt = Field(
        description="Pixels high the characters of a word have to stand in the "
        "picture; smaller ones read as noise."
    )
    reach: Annotated[float, Field(ge=0)] = Field(
        description="How far outside an individual's outline a word may be "
        "and still hang on it, in heights of the word: a tag hangs from an ear, "
        "and an outline may leave it out. Every other individual's outline has "
        "to be more than this further from the word."
    )
    length_max: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description="How long an individual is at most in the picture, in "
        "heights of the word it wears. Close to the camera its head and body may "
        "have an outline each; those near a word that are together no longer than "
        "this are of one individual, which the word then names. Outlines near a "
        "word are of different individuals unless given.",
    )
    finder_confidence: Probability = Field(
        description="How sure the finder must be of a word."
    )
    confidence: Probability = Field(
        description="How sure the reader must be of the character of a name it "
        "is least sure of, for the read to count."
    )
    reads_min: PositiveInt = Field(
        description="Pictures a name must be read on so, somewhere else on each, "
        "to be the individual's name: what a camera writes in its picture never "
        "moves."
    )
    kept_max: PositiveInt = Field(
        description="The tallest words read on a track that are kept as "
        "pictures, to train a reader with."
    )

    @field_validator("pattern")
    @classmethod
    def regular_expression(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as error:
                raise ValueError(f"is not a regular expression: {error}") from error
        return value


class DepartureConfig(ConfigModel):
    """When an individual has come out of a place where an identity provider
    says who is, and whether the provider's word is about it."""

    inside_min: PositiveDuration = Field(
        description="Seconds a track must still be followed after its outline "
        "came over the exit before it counts as having come out."
    )
    named_max: PositiveDuration = Field(
        description="Seconds before it came over the exit from which the "
        "provider's word counts."
    )
    appeared_max: Duration = Field(
        description="Seconds after it was first seen within which one whose "
        "box stays over the exit until its outline reaches it counts as first "
        "seen there; an individual that steps out is often first seen just "
        "beside it or momentarily split by gate bars."
    )
    early_max: Duration = Field(
        description="Seconds one that came out waits for the place to say that "
        "it let it out; the camera may see it leave before the place says so."
    )
    repeat_max: Duration = Field(
        description="Seconds within which another refusal of the same "
        "individual cancels the previous refused track's naming and pictures, "
        "since it never left the place."
    )


class FindingConfig(ConfigModel):
    """How the point where an individual comes out of a place is found, on a
    camera whose exit for that place is set to `"auto"`: there the individuals
    a place lets out are first seen, time and again, and seldom anyone else."""

    columns: PositiveInt = Field(
        description="The picture is laid out in this many columns of cells; "
        "an individual first seen counts in the cells it was in until it had "
        "been followed for `lived_min`, and in the eight around each."
    )
    rows: PositiveInt = Field(description="And in this many rows.")
    before: Duration = Field(
        description="Seconds before the place lets an individual out from "
        "which one first seen may be it; the camera may see it leave before "
        "the place says so."
    )
    after: Duration = Field(
        description="Seconds after the place identifies the next until which "
        "one first seen may be the one it let out."
    )
    waited_max: PositiveDuration = Field(
        description="Seconds after it let one out until which that one may "
        "be first seen, where the place identifies no next one sooner."
    )
    lived_min: Duration = Field(
        description="Seconds a track must be followed to count as an "
        "individual first seen."
    )
    let_out_min: PositiveInt = Field(
        description="How many individuals the place must have let out before "
        "its exit is looked for."
    )
    share_min: Probability = Field(
        description="An exit's cell had an individual first seen in at least "
        "this share of the times the place let one out."
    )
    contrast_min: Annotated[float, Field(gt=0)] = Field(
        description="And individuals are first seen there at least this many "
        "times as often in those times as in the rest of the time."
    )
    recent_max: PositiveInt = Field(
        description="The exit is looked for among the last this many that the "
        "place let out: a camera that saw none of them come out for a night "
        "finds it the next day all the same."
    )
    found_min: PositiveInt = Field(
        description="How many times in a row, each after the place let "
        "another one out, the exit must be found before it counts."
    )
    moved_max: Probability = Field(
        description="And it lies at most this far from where it was found the "
        "time before, as a fraction of the picture's width and height."
    )


class PlacesConfig(ConfigModel):
    """How an individual gets the name that an identity provider gave it at a
    place, such as a milking robot, as it comes out of there."""

    departure: DepartureConfig
    finding: FindingConfig


class VisitConfig(ConfigModel):
    """Which pictures are taken of an individual while it is followed, after
    it came by a name."""

    time_max: PositiveDuration = Field(
        description="Seconds it is followed after it came by a name."
    )
    interval: Duration = Field(description="Seconds between two pictures.")
    same_min: Probability = Field(
        description="A picture that is less like every picture taken before "
        "it than this, as cosine likeness, is taken to show another "
        "individual, which the tracker went on with: it and those after it "
        "are not kept. The model that recognises says how alike they are, "
        "and without one the pictures' model.",
    )
    area_min: Probability = Field(
        description="Share of the camera's picture that its box has to cover.",
    )
    edge_area_min: Probability = Field(
        description="That share for a box that touches an edge of the camera's "
        "picture; one that touches two is never kept.",
    )
    covered_max: Probability = Field(
        description="Share of its box that may lie inside the outlines of "
        "others on a picture; one without an outline counts with its box.",
    )
    lost_max: Duration = Field(
        description="Seconds after a track was lost in which a new one may be "
        "taken to show the same individual, with its name and its pictures: a "
        "tracker may give an individual a new number. Only with a model that "
        "recognises.",
    )
    lost_same_min: Probability = Field(
        description="How alike the most alike pictures of the two have to be "
        "for it, as the model that recognises sees them, as cosine likeness. "
        "It asks more than `same_min`: a track says by itself that it is still "
        "the same individual, and a new one does not. A tracker's number that "
        "moved to another individual is taken to be on a neighbour from this "
        "likeness on.",
    )
    lost_distance_max: Probability = Field(
        description="How far from where the one was lost the other may appear, "
        "between their boxes' centres, as a share of the picture's diagonal.",
    )
    end_away: PositiveDuration = Field(
        description="Seconds out of sight after which the following ends."
    )


class PicturesConfig(ConfigModel):
    """Which pictures are kept of an individual that came by a name, as a
    model sees them that says how alike two pictures are."""

    model: OnnxFile = Field(
        description="ONNX embedding model that says how alike two pictures "
        "are, as a path or an http(s) URL ending in .onnx. It need not know "
        "the individuals; the numbers below belong to it.",
    )
    size: PositiveInt | None = Field(
        default=None,
        description="Side, in pixels, of the square pictures the model is "
        "given, for a model that takes pictures of any size.",
    )
    visit: VisitConfig
    alike_max: Probability = Field(
        description="A picture is kept when it is less like every picture kept "
        "under its name than this, as cosine likeness, so the pictures of a "
        "name differ.",
    )


class IdentityPresetConfig(PresetConfig):
    detector: Id | None = Field(
        default=None, description="The detector that the preset brought with it."
    )


class IndividualsConfig(ConfigModel):
    """Follow individuals of tracked classes and say who each is, in every detector."""

    preset: IdentityPresetConfig | None = None

    model: OnnxFile | None = Field(
        default=None,
        description="ONNX embedding model that recognises individuals, as a path "
        "or an http(s) URL ending in .onnx. Without one, an individual has the "
        "name a person or a provider gave it for as long as it is tracked.",
    )
    labels: Annotated[tuple[NonEmptyString, ...], Field(min_length=1)] = Field(
        description="Detection classes whose tracked objects are individuals. An "
        "object of any of them has the first one, so the classes that a model "
        "takes such an individual for by mistake can follow it."
    )
    precision: Annotated[float, Field(gt=0, le=1)] = Field(
        default=0.99,
        description="Share of names that must be right when the installation sets "
        "its naming threshold from its own named sightings.",
    )
    floor: FloorConfig | None = Field(
        default=None,
        description="Go on with an individual from one camera to another where "
        "both see the same floor, which is found by itself.",
    )
    places: PlacesConfig | None = Field(
        default=None,
        description="Name the individuals that come out of the places marked on "
        "a camera (`exits`), where an identity provider says who is. Without "
        "it nobody is named there.",
    )
    readers: dict[ReaderName, ReaderConfig] = Field(
        default_factory=dict,
        description="Read the name each individual carries on itself, such as "
        "the number on its tag, and name it so, on the cameras that ask for "
        "it (`readers`); each reader by a name of its own, such as ear-tag, "
        "under which it names.",
    )
    pictures: PicturesConfig = Field(
        description="Which pictures are kept of an individual that came by a "
        "name, and the model that says how alike two of them are."
    )

    @field_validator(
        "labels",
        mode="before",
        json_schema_input_type=NonEmptyString | list[NonEmptyString],
    )
    @classmethod
    def normalize_labels(cls, value: object) -> object:
        return one_or_more(value)

    @field_validator("readers")
    @classmethod
    def own_names(cls, value: dict[str, ReaderConfig]) -> dict[str, ReaderConfig]:
        if taken := {"person", "agrigate"} & value.keys():
            raise ValueError(f"A reader cannot be called {min(taken)}")
        return value
