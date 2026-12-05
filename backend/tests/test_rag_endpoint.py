import json
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import create_app
from app.models.repository import RepositoryProcessingStatus
from app.persistence.sqlite_database import SQLiteDatabase
from app.rag.chat_context import ConversationContext
from app.rag.rag_service import ModelQuotaExceeded, RagAnswer, RagAnswerStream, RagSource
from app.services.chat_service import ChatService
from app.services.repository_processing import RepositoryProcessingStore
from app.services.repository_service import RepositoryDetails


class FakeRagService:
    def __init__(self):
        self.calls = []
        self.stream_calls = []
        self.conversations = []

    def answer(self, repository_id, question, *, top_k=None, conversation=()):
        self.calls.append((repository_id, question, top_k))
        self.conversations.append(conversation)
        return RagAnswer(
            answer="The login function handles authentication [S1].",
            sources=[
                RagSource(
                    citation_id="S1",
                    vector_id="chunk_123",
                    score=0.9,
                    vector_score=0.85,
                    lexical_score=1.0,
                    exact_match_score=1.0,
                    structural_score=1.0,
                    file_path="src/auth.py",
                    language="python",
                    chunk_type="function",
                    symbol_name="login",
                    symbol_start_line=10,
                    symbol_end_line=11,
                    source_ranges=[{"start_line": 10, "end_line": 11}],
                    content="def login(): pass",
                )
            ],
        )

    def stream_answer(self, repository_id, question, *, top_k=None, conversation=(), on_progress=None):
        self.stream_calls.append((repository_id, question, top_k))
        if on_progress is not None:
            on_progress("searching")
            on_progress("verifying")
        answer = self.answer(repository_id, question, top_k=top_k, conversation=conversation)
        return RagAnswerStream(
            chunks=iter(["The login function ", "handles authentication [S1]."]),
            sources=answer.sources,
        )


def test_lifespan(rag_service):
    @asynccontextmanager
    async def lifespan(app):
        app.state.rag_service = rag_service
        app.state.repository_processing_store = RepositoryProcessingStore()
        app.state.settings = SimpleNamespace()
        yield

    return lifespan


class RagEndpointTests(unittest.TestCase):
    def test_quota_error_is_distinct_from_an_abstention_on_both_routes(self):
        class QuotaLimitedRagService(FakeRagService):
            def answer(self, repository_id, question, *, top_k=None, conversation=()):
                raise ModelQuotaExceeded("Gemini quota reached")

        application = create_app(lifespan=test_lifespan(QuotaLimitedRagService()))
        with TestClient(application) as client:
            response = client.post(
                "/api/repositories/repo_babb91aa/ask", json={"question": "Where is login?"}
            )
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.json()["detail"], "Gemini quota reached")

            response = client.post(
                "/api/repositories/repo_babb91aa/ask/stream", json={"question": "Where is login?"}
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn('event: error\ndata: {"status": 429, "message": "Gemini quota reached"}',
                          response.text)
            self.assertNotIn("event: token", response.text)
            self.assertNotIn("event: done", response.text)

    def test_returns_grounded_answer_and_sources(self):
        service = FakeRagService()
        app = create_app(lifespan=test_lifespan(service))

        with TestClient(app) as client:
            response = client.post(
                "/api/repositories/repo_babb91aa/ask",
                json={
                    "question": "Where is authentication implemented?",
                    "top_k": 5,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["sources"][0]["citation_id"], "S1")
        self.assertEqual(body["sources"][0]["file_path"], "src/auth.py")
        self.assertEqual(
            service.calls,
            [
                (
                    "repo_babb91aa",
                    "Where is authentication implemented?",
                    5,
                )
            ],
        )

    def test_returns_503_when_gemini_rag_is_disabled(self):
        app = create_app(lifespan=test_lifespan(None))

        with TestClient(app) as client:
            response = client.post(
                "/api/repositories/repo_babb91aa/ask",
                json={"question": "Where is authentication?"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("GEMINI_ENABLED", response.json()["detail"])

    def test_configured_question_length_limit_is_enforced(self):
        service = FakeRagService()

        @asynccontextmanager
        async def lifespan(app):
            app.state.rag_service = service
            app.state.repository_processing_store = RepositoryProcessingStore()
            app.state.settings = SimpleNamespace(
                rag_max_question_characters=10
            )
            yield

        app = create_app(lifespan=lifespan)
        with TestClient(app) as client:
            response = client.post(
                "/api/repositories/repo_babb91aa/ask",
                json={"question": "This question is too long"},
            )

        self.assertEqual(response.status_code, 422)
        self.assertIn("10 characters", response.json()["detail"])

    def test_successful_answer_is_saved_to_the_repository_chat(self):
        service = FakeRagService()
        with TemporaryDirectory() as temporary_directory:
            database = SQLiteDatabase(
                Path(temporary_directory) / "assistant.db"
            )
            database.initialize()
            processing_store = RepositoryProcessingStore(database)
            processing_store.create(
                RepositoryDetails(
                    repository_id="repo_babb91aa",
                    chat_id="chat_babb91aa",
                    repository_name="example",
                    repository_owner="owner",
                    repository_url="https://github.com/owner/example",
                    local_path="storage/repositories/repo_babb91aa",
                    status="queued",
                )
            )
            processing_store.transition(
                "repo_babb91aa",
                RepositoryProcessingStatus.READY,
            )
            chat_service = ChatService(database)

            @asynccontextmanager
            async def lifespan(app):
                app.state.rag_service = service
                app.state.repository_processing_store = processing_store
                app.state.chat_service = chat_service
                app.state.settings = SimpleNamespace()
                yield

            app = create_app(lifespan=lifespan)
            with TestClient(app) as client:
                response = client.post(
                    "/api/repositories/repo_babb91aa/ask",
                    json={"question": "Where is authentication?"},
                )

            chat = chat_service.get_chat("chat_babb91aa")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["chat_id"], "chat_babb91aa")
        self.assertEqual(chat.summary.message_count, 2)
        self.assertEqual(chat.messages[0].role, "user")
        self.assertEqual(chat.messages[1].sources[0]["citation_id"], "S1")

    def test_stream_returns_sse_events_and_saves_completed_answer(self):
        service = FakeRagService()
        with TemporaryDirectory() as temporary_directory:
            database = SQLiteDatabase(Path(temporary_directory) / "assistant.db")
            database.initialize()
            processing_store = RepositoryProcessingStore(database)
            processing_store.create(
                RepositoryDetails(
                    repository_id="repo_babb91aa",
                    chat_id="chat_babb91aa",
                    repository_name="example",
                    repository_owner="owner",
                    repository_url="https://github.com/owner/example",
                    local_path="storage/repositories/repo_babb91aa",
                    status="queued",
                )
            )
            processing_store.transition(
                "repo_babb91aa",
                RepositoryProcessingStatus.READY,
            )
            chat_service = ChatService(database)

            @asynccontextmanager
            async def lifespan(app):
                app.state.rag_service = service
                app.state.repository_processing_store = processing_store
                app.state.chat_service = chat_service
                app.state.settings = SimpleNamespace(
                    rag_max_question_characters=4_000
                )
                yield

            app = create_app(lifespan=lifespan)
            with TestClient(app) as client:
                seed = client.post(
                    "/api/repositories/repo_babb91aa/ask",
                    json={"question": "Where is authentication?"},
                )
                self.assertEqual(seed.status_code, 200)
                response = client.post(
                    "/api/repositories/repo_babb91aa/ask/stream",
                    json={"question": "Explain it in detail", "top_k": 5},
                )
            chat = chat_service.get_chat("chat_babb91aa")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertIn("event: sources", response.text)
        self.assertIn("event: token", response.text)
        self.assertIn("event: done", response.text)
        events = [
            (name.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
            for block in response.text.strip().split("\n\n")
            for name, data in [block.split("\n", 1)]
        ]
        self.assertEqual([name for name, _ in events],
                         ["status", "status", "status", "sources", "status", "token", "token", "done"])
        self.assertEqual(
            [data["phase"] for name, data in events if name == "status"],
            ["preparing_context", "searching", "verifying", "displaying"],
        )
        self.assertEqual(
            "".join(data["text"] for name, data in events if name == "token"),
            events[-1][1]["answer"],
        )
        self.assertEqual(chat.summary.message_count, 4)
        self.assertEqual(chat.messages[2].content, "Explain it in detail")
        self.assertEqual(service.conversations[0], ConversationContext())
        (previous,) = service.conversations[1].recent
        self.assertEqual(previous.question, "Where is authentication?")
        self.assertEqual(previous.source_hints, ("login", "src/auth.py"))
        self.assertEqual(
            chat.messages[3].content,
            "The login function handles authentication [S1].",
        )


if __name__ == "__main__":
    unittest.main()
