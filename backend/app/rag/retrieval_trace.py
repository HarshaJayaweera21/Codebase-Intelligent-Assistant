import json
import logging
from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4

from app.vectorstores.pinecone_vector_store import RetrievedDocument


# Inherit Uvicorn's console handler without enabling debug logs for SDKs.
logger = logging.getLogger("uvicorn.error.rag")


@dataclass(frozen=True)
class RetrievalTrace:
    repository_id: str
    request_id: str = field(default_factory=lambda: uuid4().hex[:10])

    def log(self, event: str, **details: object) -> None:
        logger.info("RAG_TRACE %s", json.dumps({
            "request": self.request_id,
            "repository": self.repository_id,
            "event": event,
            **details,
        }, ensure_ascii=True))


def describe_hits(
    hits: list[RetrievedDocument],
    *,
    score_field: Literal["score", "lexical_score", "vector_score"] = "score",
) -> list[dict[str, object]]:
    return [
        {
            "rank": rank,
            "chunk": hit.vector_id,
            "file": hit.document.metadata.get("file_path"),
            "symbol": hit.document.metadata.get("symbol_name"),
            "ranges": hit.document.metadata.get("source_ranges"),
            "score": round(getattr(hit, score_field), 6),
        }
        for rank, hit in enumerate(hits, start=1)
    ]
