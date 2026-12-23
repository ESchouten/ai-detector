"""What every part of the contract has in common."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

SightingId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Name = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Shape(BaseModel):
    """A part of a file or message. What stands under an attribute is in the
    schema too, and so in the web application's types."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)
