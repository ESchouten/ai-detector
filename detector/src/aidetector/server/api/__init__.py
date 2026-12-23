"""The API under /api/v1, one module for each part of the app."""

from aidetector.server.api import (
    access,
    alerts,
    cameras,
    connections,
    detectors,
    identities,
    live,
    logs,
    recordings,
    runtime,
    settings,
    storage,
)

ROUTERS = [
    module.router
    for module in (
        access,
        runtime,
        settings,
        cameras,
        detectors,
        alerts,
        connections,
        recordings,
        identities,
        storage,
        logs,
        live,
    )
]
