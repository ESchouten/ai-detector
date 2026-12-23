"""Embeddings and sightings made up by hand, for the tests of who is who."""

import numpy as np

from aidetector.individuals.scoring import NamedSighting


def direction(*values):
    """An embedding that points one way."""
    vector = np.asarray(values, np.float32)
    return vector / np.linalg.norm(vector)


def embedded(name, day, *vectors):
    """A named sighting as galleries compare it, with made-up embeddings."""
    return NamedSighting(
        f"{name} on day {day}", name, f"2026-10-{day:02d}", np.stack(vectors)
    )
