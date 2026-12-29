"""Everything the detector and the server tell each other, apart from
the settings in `configuration`.

They are two programs. What must last is in files, and what is only true now
goes from one to the other in messages. Each file and message has its one
definition here; `generate-schema` writes them to `config/contract.schema.json`,
for other software that reads them.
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
from aidetector.contract.messages import (
    Alert,
    AlertClip,
    Happened,
    Known,
    LiveCameras,
    LiveFrame,
    LivePicture,
    StatusRecord,
    Stop,
    Watch,
    Words,
)
from aidetector.contract.recordings import EventMetadata, ManualReview
from aidetector.contract.shape import Shape


class Contract(Shape):
    """What the detector and the server tell each other."""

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
    status: StatusRecord
    cameras: LiveCameras
    picture: LivePicture
    frame: LiveFrame
    alert: Alert
    alert_clip: AlertClip
    stop: Stop
    watch: Watch
    happened: Happened
    known: Known
    words: Words
