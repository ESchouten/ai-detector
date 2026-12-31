"""The files in the folder of a kind of individual, each replaced whole."""

import logging
from pathlib import Path

from pydantic import BaseModel, ValidationError

from aidetector.adapters.files import replace_file
from aidetector.application.ports import IdentificationUnavailable

logger = logging.getLogger(__name__)


class Folder:
    def __init__(self, path: Path):
        self.path = path

    def read[T: BaseModel](self, kind: type[T], name: str) -> T:
        """A file, or an empty one when there is none."""
        try:
            return kind.model_validate_json((self.path / name).read_bytes())
        except FileNotFoundError:
            return kind()
        except OSError as error:
            raise IdentificationUnavailable(f"Cannot read {name}: {error}") from error

    def noted[T: BaseModel](self, kind: type[T], name: str) -> T:
        """A file that only the detector writes, or an empty one when it is not
        understood: what it says is found again."""
        try:
            return self.read(kind, name)
        except ValidationError:
            logger.warning("%s is not understood and made again", name)
            return kind()

    def write(self, name: str, content: BaseModel | bytes) -> None:
        if isinstance(content, BaseModel):
            content = content.model_dump_json().encode()
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            replace_file(self.path / name, content)
        except OSError as error:
            raise IdentificationUnavailable(f"Cannot write {name}: {error}") from error
