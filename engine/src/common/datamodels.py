"""Pydantic building blocks shared by every package."""

from pydantic import BaseModel, ConfigDict


class FrozenModel(BaseModel):
    """Immutable, and strict about unknown keys so a typo in a config fails loudly."""

    model_config = ConfigDict(frozen=True, extra="forbid")
