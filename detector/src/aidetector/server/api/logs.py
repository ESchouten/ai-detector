"""What the detector said, and diagnostics to send for support."""

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse, StreamingResponse

from aidetector.server.about import VERSION
from aidetector.server.api.common import The
from aidetector.server.downloads import diagnostic_files, today, zipped

router = APIRouter(tags=["logs"])


@router.get("/logs/detector", response_class=PlainTextResponse)
def detector(server: The) -> str:
    """The start of the detector's last run and its latest lines."""
    return server.supervisor.transcript.read()


@router.get("/logs/diagnostics")
def diagnostics(server: The) -> StreamingResponse:
    runtime = server.supervisor.status().model_dump(mode="json")
    return StreamingResponse(
        zipped(diagnostic_files(server.paths.data, VERSION, runtime)),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="AI-Detector-diagnostics-{today()}.zip"'
        },
    )
