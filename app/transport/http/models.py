"""Private DTOs for the provisional HTTP entry contract."""

import re
from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    model_validator,
)

__all__: tuple[str, ...] = ()


class _RetrievalRequestDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool
    query: StrictStr | None = Field(default=None, min_length=1)
    top_k: StrictInt = Field(default=5, ge=1, le=50)

    @model_validator(mode="after")
    def _validate_disabled_shape(self) -> "_RetrievalRequestDto":
        if not self.enabled and (self.query is not None or self.top_k != 5):
            raise ValueError("disabled retrieval cannot carry options")
        return self


class _AgentHistoryMessageDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: StrictStr = Field(min_length=1, max_length=20_000)

    @model_validator(mode="after")
    def _validate_content(self) -> "_AgentHistoryMessageDto":
        if not self.content.strip():
            raise ValueError("history content cannot be blank")
        return self


class _ToolsRequestDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool


class _AgentRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: StrictStr = Field(min_length=1)
    history: list[_AgentHistoryMessageDto] = Field(default_factory=list, max_length=20)
    retrieval: _RetrievalRequestDto | None = None
    prompt: "_RuntimePromptRequestDto | None" = None
    tools: _ToolsRequestDto | None = None

    @model_validator(mode="after")
    def _validate_history(self) -> "_AgentRunRequest":
        if sum(len(item.content) for item in self.history) > 64_000:
            raise ValueError("history is too large")
        if any(
            item.role != ("user" if index % 2 == 0 else "assistant")
            for index, item in enumerate(self.history)
        ) or (self.history and self.history[-1].role != "assistant"):
            raise ValueError("history must contain complete alternating turns")
        return self


class _RuntimePromptRequestDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: StrictStr = Field(min_length=1, max_length=128)
    version: StrictInt | None = Field(default=None, gt=0)
    variables: dict[StrictStr, StrictStr] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_runtime_prompt(self) -> "_RuntimePromptRequestDto":
        variable = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
        if (
            not self.prompt_id.strip()
            or len(self.variables) > 50
            or any(
                not variable.fullmatch(name)
                or name in {"question", "context"}
                or len(value) > 20_000
                for name, value in self.variables.items()
            )
        ):
            raise ValueError("invalid runtime prompt")
        return self


class _RetrievalCitationDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_id: int
    source_name: str
    chunk_index: int
    score: float


class _RuntimeRetrievalOutcomeDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    performed: Literal[True]
    outcome: Literal["matches", "no_matches"]
    citations: list[_RetrievalCitationDto]


class _PromptResolutionDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    version: int


class _WebSearchSourceDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    url: str


class _WebSearchOutcomeDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    performed: Literal[True]
    outcome: Literal["matches", "no_matches"]
    sources: list[_WebSearchSourceDto]


class _AgentRunResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output: str
    retrieval: _RuntimeRetrievalOutcomeDto | None = None
    prompt: _PromptResolutionDto | None = None
    web_search: _WebSearchOutcomeDto | None = None


class _ToolCapabilitiesDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    names: list[str]


class _CapabilitiesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tools: _ToolCapabilitiesDto


class _ErrorDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str


class _AgentRunError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: _ErrorDetail


class _KnowledgeSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: StrictStr = Field(min_length=1)
    top_k: StrictInt = Field(default=5, ge=1, le=50)


class _KnowledgeDocumentDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    filename: str
    content_hash: str
    source_size_bytes: int
    chunk_count: int
    status: str
    failure_code: str | None
    created_at: datetime


class _KnowledgeDocumentListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[_KnowledgeDocumentDto]


class _KnowledgeIngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    filename: str
    chunk_count: int
    status: str


class _KnowledgeSearchMatchDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    chunk_id: str
    content: str
    source_name: str
    chunk_index: int
    score: float


class _KnowledgeSearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matches: list[_KnowledgeSearchMatchDto]


class _EmbeddingFingerprintDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    dimension: int
    normalization: str
    index_version: int


class _KnowledgeIndexStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: str
    active_generation: str | None
    rebuilding_generation: str | None
    active_fingerprint: _EmbeddingFingerprintDto | None
    configured_fingerprint: _EmbeddingFingerprintDto
    rebuild_required: bool
    document_count: int
    chunk_count: int
    indexed_source_bytes: int
    schema_version: int
    last_failure_code: str | None


class _KnowledgeRebuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _KnowledgeRebuildResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rebuild_id: str
    status: str


class _PromptCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: StrictStr
    system_template: StrictStr
    user_template: StrictStr
    required_variables: list[StrictStr]


class _PromptVersionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_template: StrictStr
    user_template: StrictStr
    required_variables: list[StrictStr]


class _PromptActivateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: StrictInt = Field(gt=0)


class _PromptRenderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variables: dict[StrictStr, StrictStr]
    version: StrictInt | None = Field(default=None, gt=0)


class _PromptVersionDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    version: int
    system_template: str
    user_template: str
    required_variables: list[str]
    active: bool
    created_at: datetime


class _PromptSummaryDto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    name: str
    active_version: int
    created_at: datetime


class _PromptListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompts: list[_PromptSummaryDto]


class _PromptDetailDto(_PromptSummaryDto):
    versions: list[_PromptVersionDto]


class _PromptActivationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    active_version: int


class _PromptRenderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    version: int
    system_prompt: str
    user_prompt: str
