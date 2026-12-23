"""Everything the detector and the web application tell each other, apart from
the settings in `configuration`.

They are two programs that talk through files. Each file and message has its
one definition here; `generate-schema` writes them to
`config/contract.schema.json`, from which the web application takes its types
and checks what it reads.
"""

from aidetector.contract.individuals import (
    ExitsFile,
    MapsFile,
    NamesFile,
    PlacesFile,
    ProvidedFile,
    ReadsFile,
    SeenFile,
    SightingFile,
)
from aidetector.contract.live import LiveFrame, LiveLease, LiveSession
from aidetector.contract.recordings import EventMetadata, ManualReview
from aidetector.contract.shape import Shape
from aidetector.contract.status import StatusRecord


class Contract(Shape):
    """What the detector and the web application tell each other."""

    recording: EventMetadata
    review: ManualReview
    names: NamesFile
    provided: ProvidedFile
    places: PlacesFile
    seen: SeenFile
    exits: ExitsFile
    maps: MapsFile
    sighting: SightingFile
    reads: ReadsFile
    session: LiveSession
    frame: LiveFrame
    lease: LiveLease
    status: StatusRecord
