"""Settings for tests that are about something else."""


def watching(source: object, /, **detector) -> dict:
    """One detector, on one camera with this source."""
    return {
        "cameras": {"barn": {"source": str(source)}},
        "detectors": {"detector-1": {"cameras": {"barn": {}}, **detector}},
    }
