"""Private DTOs for Local Operator Authentication HTTP contracts."""

from pydantic import BaseModel, ConfigDict, Field, StrictStr

__all__: tuple[str, ...] = ()


class _AuthenticationSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    credential: StrictStr = Field(min_length=1, max_length=4096)


class _AuthenticationErrorDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str


class _AuthenticationError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: _AuthenticationErrorDetail
