"""The models that the settings name, and the folder with what came of them:
those the detector downloaded, and those it made for this computer."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import httpx

from aidetector.server.problems import Problem
from aidetector.server.settings.model import Settings
from aidetector.server.settings.presets import detector_models, identity_models

LINK = re.compile(r"https?://", re.IGNORECASE)
DOWNLOADED = re.compile(r"[a-f0-9]{16}")
PREPARED = "prepared"


def folder_of(link: str) -> str:
    """The folder the detector keeps a downloaded model in."""
    return hashlib.sha256(link.encode()).hexdigest()[:16]


class Models:
    def __init__(self, directory: Path, client: httpx.AsyncClient):
        self.directory = directory
        self.client = client

    async def can_be_had(self, models: Iterable[str]) -> bool:
        """The detector would stop watching for one that it cannot download."""
        links = [model for model in models if LINK.match(model)]
        return all(await asyncio.gather(*map(self._there, links)))

    async def need(self, models: Iterable[str]) -> None:
        if not await self.can_be_had(models):
            raise Problem("model_unavailable", status=503)

    async def _there(self, link: str) -> bool:
        file = PurePosixPath(urlsplit(link).path).name
        if (self.directory / folder_of(link) / file).is_file():
            return True
        try:
            first = {"Range": "bytes=0-0"}
            async with self.client.stream("GET", link, headers=first) as answer:
                return answer.is_success
        except httpx.HTTPError:
            return False

    def clear(self, settings: Settings) -> None:
        """Removes those that no detector uses, and those made for this
        computer, which are made again. Only while the detector is off."""
        used = [m for d in settings.detectors.values() for m in detector_models(d)]
        used += [m for i in settings.individuals.values() for m in identity_models(i)]
        kept = {folder_of(model) for model in used}
        # The settings can name one by its file too, from the data folder.
        files = [(self.directory.parent / model).resolve() for model in used]
        folders = self.directory.iterdir() if self.directory.is_dir() else []
        for folder in folders:
            ours = folder.name == PREPARED or DOWNLOADED.fullmatch(folder.name)
            named = any(file.is_relative_to(folder.resolve()) for file in files)
            if ours and not (folder.name in kept or named or folder.is_symlink()):
                shutil.rmtree(folder, ignore_errors=True)
