"""Shared transport and domain types."""

from __future__ import annotations

from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field

Scalar = str | int | float | bool | None
Metadata = dict[str, Scalar]


def identifier(*parts: str) -> str:
    digest = sha256()
    for part in parts:
        data = part.encode("utf-8")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()[:32]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Document(Model):
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    metadata: Metadata = Field(default_factory=dict)

    @property
    def id(self) -> str:
        return identifier(self.source, str(self.page))

    @property
    def fingerprint(self) -> str:
        return identifier(self.text)


class Chunk(Model):
    id: str
    document_id: str
    text: str
    source: str
    page: int | None = None
    start: int
    end: int
    metadata: Metadata = Field(default_factory=dict)

    @classmethod
    def span(cls, doc: Document, start: int, end: int, *, fingerprint: str | None = None) -> Chunk:
        document_id = doc.id
        return cls(
            id=identifier(document_id, fingerprint or doc.fingerprint, str(start), str(end)),
            document_id=document_id,
            text=doc.text[start:end],
            source=doc.source,
            page=doc.page,
            start=start,
            end=end,
            metadata=dict(doc.metadata),
        )


class Retrieved(Model):
    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)
    rank: int = 0


class Citation(Model):
    label: str
    chunk_id: str
    source: str
    page: int | None = None
    excerpt: str


class Turn(Model):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(max_length=8000)


class Usage(Model):
    input_tokens: int | None = None
    output_tokens: int | None = None


class Generated(Model):
    text: str
    usage: Usage | None = None


class Response(Model):
    answer: str
    sources: list[Citation]
    retrieved: list[Retrieved]
    provider: str
    insufficient: bool
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    estimated_input_tokens: int
    usage: Usage | None = None


class IngestReport(Model):
    added: int
    skipped: int
    documents: int
    chunks: int
    indexing_ms: float
    warnings: list[str] = Field(default_factory=list)
