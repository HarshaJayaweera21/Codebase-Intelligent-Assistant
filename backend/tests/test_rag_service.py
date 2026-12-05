from dataclasses import replace
import json
from typing import Any
import unittest

import httpx
from google.genai.errors import ClientError
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from app.rag.chat_context import ConversationContext, ConversationTurn, format_conversation
from app.rag.hybrid_retriever import SearchScope
from app.rag.rag_service import ModelQuotaExceeded, NO_EVIDENCE_ANSWER, RagService
from app.vectorstores.pinecone_vector_store import RetrievedDocument


def document(vector_id, content):
    return RetrievedDocument(
        vector_id=vector_id, score=0.1, vector_score=0.9, lexical_score=0.0,
        exact_match_score=0.0, structural_score=0.0,
        document=Document(page_content=content, metadata={
            "file_path": "src/auth.py",
            "source_ranges": [{"start_line": 10, "end_line": 11}],
        }),
    )


FIRST = document("first", "def login(user): authenticate(user)")
SECOND = document("second", "def authenticate(user): return user.active")
VERIFIED = {"answers_question": True, "supported_claim_numbers": [1]}


def refine(query):
    return {"missing_fact": "Authentication check", "query": query}


def draft(*ids):
    return {"claims": [{"text": "Authentication checks whether the user is active.", "evidence_ids": ids}]}


class FakeRetriever:
    def __init__(self, *results):
        self.results = iter(results)
        self.calls = []
        self.revision = "current"
        self.overview_results = []
        self.scopes = []

    def repository_revision(self, repository_id):
        return self.revision

    def overview(self, repository_id, *, limit):
        return self.overview_results[:limit]

    def search(self, repository_id, query, *, top_k, scope=None, trace=None):
        self.scopes.append(scope)
        self.calls.append((repository_id, query, top_k))
        return next(self.results)


class FakeModel(BaseChatModel):
    results: list[Any]
    calls: list[str] = Field(default_factory=list)
    system_prompts: list[str] = Field(default_factory=list)
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "fixture"

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        return self.bind(**kwargs)

    def with_structured_output(self, schema):
        return RunnableLambda(self._next_response)

    def _next_response(self, messages):
        self.system_prompts.append(messages[0].content)
        self.calls.append(next(message.content for message in messages if isinstance(message, HumanMessage)))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = self._next_response(messages)
        if "query" in result:
            tool_name = "refine_repository_search"
        elif "claims" in result:
            tool_name = "AnswerDraft"
        else:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Unstructured answer"))])
        message = AIMessage(content="", tool_calls=[{
            "name": tool_name, "args": result, "id": f"call-{len(self.calls)}",
        }])
        return ChatResult(generations=[ChatGeneration(message=message)])


class RagServiceTests(unittest.TestCase):
    def set_up_service(self, results, *responses, max_context=20_000, trace_enabled=False):
        self.retriever = FakeRetriever(*results)
        self.model = FakeModel(results=list(responses))
        return RagService(
            retriever=self.retriever, chat_model=self.model, default_top_k=5,
            max_context_characters=max_context,
            trace_enabled=trace_enabled,
        )

    def test_follow_up_search_uses_previous_topic_and_verifies_fresh_evidence(self):
        heuristic = document("food", "def foodHeuristic(state, problem): return 0")
        service = self.set_up_service(
            [[heuristic]],
            {"claims": [{"text": "The heuristic returns zero.", "evidence_ids": ["S1"]}]},
            VERIFIED,
        )
        history = ConversationContext(recent=(ConversationTurn(
            "How is the food heuristic implemented?",
            "Earlier answer wording. [S99]",
            ("foodHeuristic", "searchAgents.py"),
        ),))

        result = service.answer("repo_a", "Explain it in detail", conversation=history)

        self.assertEqual(len(self.model.calls), 2)
        self.assertIn("foodHeuristic searchAgents.py", self.retriever.calls[0][1])
        for prompt in self.model.calls:
            self.assertIn("Question: Explain it in detail", prompt)
            memory, evidence = prompt.split("\n\nEvidence:\n", 1)
            self.assertIn("Earlier answer wording.", memory)
            self.assertNotIn("S99", memory)
            self.assertNotIn("Earlier answer wording.", evidence)
            self.assertIn(heuristic.document.page_content, evidence)
        self.assertEqual([source.vector_id for source in result.sources], ["food"])

    def test_explicit_topic_change_searches_the_new_question_unchanged(self):
        service = self.set_up_service([[FIRST]], draft("S1"), VERIFIED)
        history = ConversationContext(recent=(
            ConversationTurn("How is the food heuristic implemented?", "Prior answer"),
        ))
        question = "Where is authentication implemented?"

        service.answer("repo_a", question, conversation=history)

        self.assertEqual(self.retriever.calls, [("repo_a", question, 5)])

    def test_conversation_budget_keeps_three_recent_turns_and_the_summary(self):
        history = tuple(
            ConversationTurn(f"Question {index}? " + "detail " * 180,
                             f"Answer {index}. " + "long answer " * 180,
                             ("source_hint " * 30,))
            for index in range(20)
        )

        context = format_conversation(ConversationContext(recent=history, summary="Earlier topic. " * 200))

        self.assertLessEqual(len(context), 4_800)
        older, recent = context.split("Recent exchanges:", 1)
        self.assertEqual(recent.count("User:"), 3)
        self.assertIn("User: Question 17?", recent)
        self.assertIn("User: Question 19?", recent)
        self.assertIn("Earlier topic.", older)
        self.assertNotIn("Question 16?", older)
        self.assertNotIn("long answer", older)
        self.assertNotIn("Question 0?", older)

    def test_trace_distinguishes_retrieved_visible_and_cited_chunks(self):
        large = replace(FIRST, document=Document(page_content="private fixture " * 400))
        service = self.set_up_service(
            [[large], [SECOND]], refine("authenticate definition"), draft("S2"), VERIFIED,
            max_context=1_000, trace_enabled=True,
        )
        with self.assertLogs("uvicorn.error.rag", level="INFO") as captured:
            service.answer("repo_a", "How does login authenticate?")
        events = [json.loads(line.split("RAG_TRACE ", 1)[1]) for line in captured.output]
        self.assertEqual(len({event["request"] for event in events}), 1)
        self.assertEqual(
            [event["round"] for event in events if event["event"] == "search_started"], [1, 2],
        )
        evidence = [event for event in events if event["event"] == "evidence_for_model"][-1]
        self.assertEqual(evidence["omitted"], ["S1"])
        self.assertEqual([item["citation"] for item in evidence["chunks"]], ["S2"])
        self.assertEqual(events[-1]["citations"], ["S2"])
        self.assertEqual(events[-1]["refinements"], 1)
        self.assertNotIn("private fixture", "\n".join(captured.output))

    def test_inventory_verifier_requests_scoped_search_when_only_discovery_is_cited(self):
        client = document("client", "def discover_commands(): return client.list_commands()")
        registration = document("registration", '@registry.command(name="build")\ndef run(): pass')
        service = self.set_up_service(
            [[client], [registration]],
            {"claims": [{"text": "The client discovers commands.", "evidence_ids": ["S1"]}]},
            {"answers_question": False, "supported_claim_numbers": [1],
             "missing_fact": "The registered command names", "refined_query": "command registration name",
             "file_path": "src/commands.py"},
            {"claims": [{"text": "The repository registers the build command.", "evidence_ids": ["S2"]}]},
            VERIFIED,
        )
        result = service.answer("repo_a", "Which commands are implemented?")
        self.assertEqual(self.retriever.scopes, [None, SearchScope("src/commands.py")])
        self.assertIn("even if every claim is accurate", self.model.system_prompts[1])
        self.assertIn("Change the search terms or narrow the scope", self.model.system_prompts[0])
        self.assertIn("Follow-up searches remaining: 2", self.model.calls[1])
        self.assertIn("Follow-up searches remaining: 1", self.model.calls[2])
        self.assertEqual(self.model.system_prompts[0], self.model.system_prompts[1])
        self.assertEqual(result.answer, "The repository registers the build command. [S2]")

    def test_refines_once_and_verifies_against_evidence_from_both_searches(self):
        service = self.set_up_service(
            [[FIRST], [FIRST, SECOND]], refine("authenticate definition"),
            draft("S1", "S2"), VERIFIED,
        )
        result = service.answer("repo_a", "How does login authenticate?")
        self.assertEqual(
            self.retriever.calls,
            [("repo_a", "How does login authenticate?", 5),
             ("repo_a", "authenticate definition", 5)],
        )
        self.assertIn(FIRST.document.page_content, self.model.calls[-1])
        self.assertIn(SECOND.document.page_content, self.model.calls[-1])
        search_tool = next(tool for tool in self.model.bound_tools if getattr(tool, "name", None) == "refine_repository_search")
        self.assertNotIn("repository_id", search_tool.tool_call_schema.model_json_schema()["properties"])
        self.assertTrue(result.answer.endswith("[S1] [S2]"))
        self.assertEqual([source.citation_id for source in result.sources], ["S1", "S2"])

    def test_stops_after_two_refinements_without_drafting_from_insufficient_evidence(self):
        third = replace(SECOND, vector_id="third")
        service = self.set_up_service(
            [[FIRST], [SECOND], [third]], refine("second"), refine("third"), refine("fourth")
        )
        self.assertEqual(service.answer("repo_a", "first").answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(len(self.retriever.calls), 3)
        self.assertEqual(len(self.model.calls), 3)

    def test_rejects_duplicate_query(self):
        service = self.set_up_service([[FIRST]], refine("  LOGIN   CODE? "))
        self.assertEqual(service.answer("repo_a", "Login code").answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(len(self.retriever.calls), 1)

    def test_stops_when_retry_adds_no_evidence(self):
        service = self.set_up_service([[FIRST], [FIRST]], refine("authenticate"))
        result = service.answer("repo_a", "login")
        self.assertEqual(result.answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(len(self.model.calls), 1)

    def test_empty_retrieval_can_refine_once(self):
        service = self.set_up_service(
            [[], [SECOND]], refine("authenticate"), draft("S1"), VERIFIED
        )
        self.assertIn("[S1]", service.answer("repo_a", "login").answer)

    def test_invented_citation_fails_closed(self):
        service = self.set_up_service([[FIRST]], draft("S2"))
        self.assertEqual(service.answer("repo_a", "login").sources, [])

    def test_citation_for_evidence_omitted_from_context_fails_closed(self):
        large = replace(FIRST, document=Document(page_content="x" * 2_000))
        service = self.set_up_service(
            [[large, SECOND]], draft("S1"), max_context=500
        )
        self.assertEqual(service.answer("repo_a", "login").answer, NO_EVIDENCE_ANSWER)
        self.assertIn("[S2]", self.model.calls[0])
        self.assertNotIn("[S1]", self.model.calls[0])

    def test_unverified_draft_never_reaches_stream(self):
        service = self.set_up_service(
            [[FIRST]], draft("S1"),
            {"answers_question": False, "supported_claim_numbers": []},
        )
        result = service.stream_answer("repo_a", "login")
        self.assertEqual("".join(result.chunks), NO_EVIDENCE_ANSWER)
        self.assertEqual(result.sources, [])

    def test_verified_stream_splits_words_and_preserves_markdown(self):
        service = self.set_up_service(
            [[FIRST]],
            {"claims": [
                {"text": "**Login** checks the user.", "evidence_ids": ["S1"]},
                {"text": "It calls `authenticate`.", "evidence_ids": ["S1"]},
            ]},
            {"answers_question": True, "supported_claim_numbers": [1, 2]},
        )
        progress = []
        stream = service.stream_answer("repo_a", "login", on_progress=progress.append)
        chunks = list(stream.chunks)
        self.assertEqual(progress, ["searching", "drafting", "verifying"])
        self.assertEqual(chunks[:2], ["**Login** ", "checks "])
        self.assertEqual("".join(chunks), "**Login** checks the user. [S1]\n\nIt calls `authenticate`. [S1]")

    def test_verifier_can_request_refinement_without_exposing_rejected_draft(self):
        service = self.set_up_service(
            [[FIRST], [SECOND]], draft("S1"),
            {"answers_question": False, "supported_claim_numbers": [],
             "missing_fact": "Actual eligibility check", "refined_query": "authenticate body"},
            draft("S2"), VERIFIED,
        )
        result = service.stream_answer("repo_a", "login")
        self.assertNotIn("[S1]", "".join(result.chunks))
        self.assertEqual([source.citation_id for source in result.sources], ["S2"])
        self.assertEqual(len(self.retriever.calls), 2)

    def test_malformed_model_response_abstains(self):
        service = self.set_up_service([[FIRST]], {"unexpected": 1})
        self.assertEqual(service.answer("repo_a", "login").answer, NO_EVIDENCE_ANSWER)

    def test_transport_retry_does_not_repeat_search(self):
        service = self.set_up_service(
            [[SECOND]], httpx.RemoteProtocolError("disconnect"),
            draft("S1"), VERIFIED,
        )
        self.assertIn("[S1]", "".join(service.stream_answer("repo_a", "login").chunks))
        self.assertEqual(len(self.retriever.calls), 1)
        self.assertEqual(len(self.model.calls), 3)

    def test_project_overview_uses_project_sources_before_distant_search_hits(self):
        service = self.set_up_service([[FIRST]], draft("S1"), VERIFIED)
        self.retriever.overview_results = [SECOND]
        result = service.answer("repo_a", "What is this project ?")
        self.assertEqual(result.sources[0].vector_id, SECOND.vector_id)
        self.assertEqual(len(self.model.calls), 2)

    def test_overview_and_architecture_question_retrieves_both_before_drafting(self):
        overview = document("overview", "A tool for importing weather observations.")
        connection = document("connection", "def start(): feed.subscribe(store.record)")
        service = self.set_up_service(
            [[overview], [connection]],
            {"claims": [
                {"text": "The project imports weather observations.", "evidence_ids": ["S1"]},
                {"text": "It registers the recorder as the feed callback.", "evidence_ids": ["S2"]},
            ]},
            {"answers_question": True, "supported_claim_numbers": [1, 2]},
            trace_enabled=True,
        )
        self.retriever.overview_results = [overview]
        question = "What does this project do, and how do the feed and store work together?"
        progress = []
        with self.assertLogs("uvicorn.error.rag", level="INFO") as captured:
            result = service.answer("repo_weather", question, on_progress=progress.append)

        self.assertEqual(self.retriever.calls, [
            ("repo_weather", "What does this project do", 5),
            ("repo_weather", "how do the feed and store work together?", 5),
        ])
        self.assertEqual(progress, ["searching", "drafting", "verifying"])
        self.assertEqual([source.vector_id for source in result.sources], ["overview", "connection"])
        self.assertEqual(len(self.model.calls), 2)
        self.assertIn(question, self.model.calls[0])
        self.assertIn("Follow-up searches remaining: 1", self.model.calls[0])
        self.assertEqual(json.loads(captured.output[-1].split("RAG_TRACE ", 1)[1])["refinements"], 0)

    def test_multi_part_search_can_refine_when_initial_searches_overlap(self):
        queue = document("queue", "def submit(job): queue.push(job)")
        completion = document("completion", "def complete(job): history.record(job)")
        service = self.set_up_service(
            [[queue], [queue], [completion]], refine("history record"),
            {"claims": [
                {"text": "Submit pushes the job to the queue.", "evidence_ids": ["S1"]},
                {"text": "Completion records the job in history.", "evidence_ids": ["S2"]},
            ]},
            {"answers_question": True, "supported_claim_numbers": [1, 2]},
        )

        result = service.answer("repo_jobs", "How are jobs queued? Where are completed jobs recorded?")

        self.assertEqual([call[1] for call in self.retriever.calls], [
            "How are jobs queued", "Where are completed jobs recorded?", "history record",
        ])
        self.assertEqual([source.vector_id for source in result.sources], ["queue", "completion"])

    def test_single_question_about_collaborating_components_stays_together(self):
        service = self.set_up_service([[FIRST]], draft("S1"), VERIFIED)
        question = "How do the login service and authentication provider work together?"

        service.answer("repo_a", question)

        self.assertEqual(self.retriever.calls, [("repo_a", question, 5)])

    def test_scoped_refinement_can_repeat_text_with_a_new_scope(self):
        service = self.set_up_service(
            [[FIRST], [SECOND]], {**refine("login behavior"), "file_path": "src/auth.py"},
            draft("S2"), VERIFIED,
        )
        result = service.answer("repo_a", "login behavior")
        self.assertIn("[S2]", result.answer)
        self.assertEqual(self.retriever.scopes, [None, SearchScope("src/auth.py")])
        self.assertEqual(self.retriever.calls[-1][-1], 12)

    def test_provider_quota_does_not_trigger_a_retrieval_retry_or_abstention(self):
        service = self.set_up_service(
            [[FIRST]], ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}}),
        )
        with self.assertRaises(ModelQuotaExceeded):
            service.answer("repo_a", "login")
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(len(self.retriever.calls), 1)

    def test_rejects_blank_question(self):
        service = self.set_up_service([])
        with self.assertRaisesRegex(ValueError, "question must not be empty"):
            service.answer("repo_a", "  ")
