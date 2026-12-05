import asyncio
from collections.abc import AsyncIterator
import json
import logging
import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

from app.models.repository import RepositoryProcessingStatus
from app.rag.chat_context import ConversationContext
from app.rag.hybrid_retriever import RepositoryIndexUnavailable
from app.rag.rag_service import (
    AnswerStreamConnectionError,
    ModelQuotaExceeded,
    RagAnswerStream,
    RagService,
    RagSource,
)
from app.services.chat_service import ChatService
from app.services.repository_processing import (
    RepositoryProcessingRecord,
    RepositoryProcessingStore,
)


router = APIRouter(prefix="/repositories", tags=["Repository questions"])
REPOSITORY_ID_PATTERN = re.compile(r"^repo_[a-f0-9]{8}$")
logger = logging.getLogger(__name__)


class RepositoryQuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=100_000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class RagSourceResponse(BaseModel):
    citation_id: str
    vector_id: str
    score: float
    vector_score: float
    lexical_score: float
    exact_match_score: float
    structural_score: float
    file_path: str
    language: str
    chunk_type: str
    symbol_name: str | None
    symbol_start_line: int | None
    symbol_end_line: int | None
    source_ranges: list[dict[str, int]]
    content: str


class RepositoryAnswerResponse(BaseModel):
    repository_id: str
    chat_id: str | None
    question: str
    answer: str
    sources: list[RagSourceResponse]


def get_rag_service(request: Request) -> RagService:
    rag_service = getattr(request.app.state, "rag_service", None)
    if rag_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Gemini RAG is disabled. Set GEMINI_ENABLED=true and add "
                "GEMINI_API_KEY in backend/.env, then restart FastAPI."
            ),
        )
    return rag_service


RagServiceDependency = Annotated[RagService, Depends(get_rag_service)]


@router.post(
    "/{repository_id}/ask",
    response_model=RepositoryAnswerResponse,
)
async def ask_repository(
    repository_id: str,
    payload: RepositoryQuestionRequest,
    request: Request,
    rag_service: RagServiceDependency,
) -> RepositoryAnswerResponse:
    _validate_repository_id(repository_id)
    _validate_question_length(request, payload.question)
    record = await run_in_threadpool(
        _require_repository_ready,
        request,
        repository_id,
    )
    chat_service: ChatService | None = (
        request.app.state.chat_service if record is not None else None
    )
    chat_id = record.chat_id if record is not None else None
    conversation = await _load_conversation(chat_service, chat_id)
    try:
        result = await run_in_threadpool(
            rag_service.answer, repository_id, payload.question, top_k=payload.top_k,
            conversation=conversation,
        )
    except ModelQuotaExceeded as error:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(error)) from error
    except AnswerStreamConnectionError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error
    except RepositoryIndexUnavailable as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    if chat_service is not None and chat_id is not None:
        await run_in_threadpool(
            chat_service.save_exchange,
            chat_id=chat_id,
            question=payload.question.strip(),
            answer=result.answer,
            sources=[source.__dict__ for source in result.sources],
        )
    return RepositoryAnswerResponse(
        repository_id=repository_id,
        chat_id=chat_id,
        question=payload.question.strip(),
        answer=result.answer,
        sources=[_source_response(source) for source in result.sources],
    )


@router.post("/{repository_id}/ask/stream")
async def stream_repository_answer(
    repository_id: str,
    payload: RepositoryQuestionRequest,
    request: Request,
    rag_service: RagServiceDependency,
) -> StreamingResponse:
    _validate_repository_id(repository_id)
    _validate_question_length(request, payload.question)
    record = await run_in_threadpool(
        _require_repository_ready,
        request,
        repository_id,
    )
    chat_service: ChatService | None = (
        request.app.state.chat_service if record is not None else None
    )
    return StreamingResponse(
        _stream_sse_events(
            rag_service=rag_service,
            repository_id=repository_id,
            chat_id=record.chat_id if record is not None else None,
            question=payload.question.strip(),
            chat_service=chat_service,
            top_k=payload.top_k,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _require_repository_ready(
    request: Request,
    repository_id: str,
) -> RepositoryProcessingRecord | None:
    processing_store: RepositoryProcessingStore = (
        request.app.state.repository_processing_store
    )
    record = processing_store.get(repository_id)
    # Namespaces indexed before SQLite persistence was introduced have no local
    # record. Pinecone remains the source of truth for those legacy namespaces.
    if record is None:
        return None
    if record.status is not RepositoryProcessingStatus.READY:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Repository is not ready for questions. Current status: "
                f"{record.status.value}."
            ),
        )
    return record


def _validate_repository_id(repository_id: str) -> None:
    if REPOSITORY_ID_PATTERN.fullmatch(repository_id) is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid repository_id.",
        )


def _validate_question_length(request: Request, question: str) -> None:
    if not question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Question must not be blank.",
        )
    maximum = getattr(
        request.app.state.settings,
        "rag_max_question_characters",
        4_000,
    )
    if len(question.strip()) > maximum:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Question must not exceed {maximum} characters.",
        )


def _source_response(source: RagSource) -> RagSourceResponse:
    return RagSourceResponse(**source.__dict__)


async def _load_conversation(
    chat_service: ChatService | None, chat_id: str | None,
) -> ConversationContext:
    if chat_service is None or chat_id is None:
        return ConversationContext()
    return await run_in_threadpool(chat_service.get_conversation_context, chat_id)


async def _stream_sse_events(
    *,
    rag_service: RagService,
    repository_id: str,
    chat_id: str | None,
    question: str,
    chat_service: ChatService | None,
    top_k: int | None,
) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    phases: asyncio.Queue[str | None] = asyncio.Queue()

    def report_progress(phase: str) -> None:
        loop.call_soon_threadsafe(phases.put_nowait, phase)

    async def prepare_answer() -> RagAnswerStream:
        try:
            if chat_id is not None and chat_service is not None:
                phases.put_nowait("preparing_context")
            conversation = await _load_conversation(chat_service, chat_id)
            return await run_in_threadpool(
                rag_service.stream_answer,
                repository_id,
                question,
                top_k=top_k,
                conversation=conversation,
                on_progress=report_progress,
            )
        finally:
            phases.put_nowait(None)

    task = asyncio.create_task(prepare_answer())
    try:
        while (phase := await phases.get()) is not None:
            yield _sse_event("status", {"phase": phase})
        stream = await task
        sources = [source.__dict__ for source in stream.sources]
        deltas = list(stream.chunks)
        answer = "".join(deltas).strip()
        if not answer:
            raise RuntimeError("The language model returned an empty answer.")
        if chat_service is not None and chat_id is not None:
            await run_in_threadpool(
                chat_service.save_exchange,
                chat_id=chat_id,
                question=question,
                answer=answer,
                sources=sources,
            )
        yield _sse_event("sources", {
            "repository_id": repository_id,
            "chat_id": chat_id,
            "question": question,
            "sources": sources,
        })
        yield _sse_event("status", {"phase": "displaying"})
        # Pace verified deltas so the browser can paint each word. Bound the
        # total pacing delay so long answers do not hold the connection open.
        pause = min(0.025, 4 / len(deltas))
        for text in deltas:
            yield _sse_event("token", {"text": text})
            await asyncio.sleep(pause)
        yield _sse_event("done", {"answer": answer})
    except ModelQuotaExceeded as error:
        yield _sse_event("error", {"status": 429, "message": str(error)})
    except AnswerStreamConnectionError as error:
        yield _sse_event("error", {"status": 503, "message": str(error)})
    except RepositoryIndexUnavailable as error:
        yield _sse_event("error", {"status": 409, "message": str(error)})
    except Exception:
        logger.exception("Streaming repository answer failed")
        yield _sse_event(
            "error",
            {"status": 500, "message": "The answer stream failed unexpectedly."},
        )
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _sse_event(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
