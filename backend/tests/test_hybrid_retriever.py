from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from langchain_core.documents import Document

from app.models.repository import RepositoryProcessingStatus
from app.persistence.sqlite_database import SQLiteDatabase
from app.rag.hybrid_retriever import HybridRetriever, SearchScope
from app.services.repository_processing import RepositoryProcessingStore
from app.services.repository_service import RepositoryDetails
from app.vectorstores.pinecone_vector_store import RetrievedDocument, create_vector_id


def chunk(repository_id, path, symbol, content):
    return Document(page_content=content, metadata={
        "repository_id": repository_id, "file_path": path, "symbol_name": symbol,
    })


class HybridRetrieverTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.database = SQLiteDatabase(Path(directory) / "assistant.db")
        self.database.initialize()
        self.store = RepositoryProcessingStore(self.database)
        self.pinecone = Mock()
        self.pinecone.search_dense.return_value = []
        self.retriever = HybridRetriever(
            self.database, self.pinecone, candidate_multiplier=8, max_documents=100
        )

    def create_repository(self, repository_id, documents=None, count=None):
        self.store.create(RepositoryDetails(
            repository_id, f"chat_{repository_id}", repository_id, "owner",
            f"https://github.com/owner/{repository_id}", f"storage/{repository_id}", "queued",
        ))
        self.store.transition(
            repository_id, RepositoryProcessingStatus.READY,
            indexed_documents=documents, indexed_document_count=count,
        )

    def test_lexical_branch_rescues_symbol_that_dense_search_missed(self):
        exact = chunk("repo_first", "lib/parse.js", "parseWidget", "return tags")
        semantic = chunk("repo_first", "lib/other.js", "readInput", "read a string")
        foreign = chunk("repo_second", "mod.py", "parseWidget", "another repository")
        self.create_repository("repo_first", [exact, semantic])
        self.create_repository("repo_second", [foreign])
        self.pinecone.search_dense.return_value = [
            RetrievedDocument(create_vector_id(semantic), 0.9, 0.9, 0, 0, 0, semantic)
        ]
        hits = self.retriever.search("repo_first", "where is parse widget?", top_k=2)
        self.assertEqual({hit.vector_id for hit in hits},
                         {create_vector_id(exact), create_vector_id(semantic)})
        self.pinecone.search_dense.assert_called_once_with(
            "repo_first", "where is parse widget?", top_k=16,
        )

    def test_rrf_merges_identical_chunk_ids_and_keeps_both_scores(self):
        exact = chunk("repo_first", "example.py", "parseWidget", "def parseWidget(): pass")
        self.create_repository("repo_first", [exact])
        chunk_id = create_vector_id(exact)
        self.pinecone.search_dense.return_value = [
            RetrievedDocument(chunk_id, 0.9, 0.9, 0, 0, 0, exact)
        ]
        result, = self.retriever.search("repo_first", "parseWidget", top_k=3)
        self.assertAlmostEqual(result.score, 2 / 61)
        self.assertEqual(result.vector_score, 0.9)
        self.assertGreater(result.lexical_score, 0)

    def test_old_repository_backfills_once_from_exact_vector_documents(self):
        exact = chunk("repo_old", "main.go", "runWorker", "func runWorker() {}")
        self.create_repository("repo_old", count=1)
        self.pinecone.list_indexed_documents.return_value = [(create_vector_id(exact), exact)]
        for _ in range(2):
            hit, = self.retriever.search("repo_old", "run worker", top_k=1)
            self.assertEqual(hit.document, exact)
        self.pinecone.list_indexed_documents.assert_called_once()

    def test_reindex_replaces_old_lexical_chunks_and_delete_cleans_them_up(self):
        old = chunk("repo_first", "code.ts", "readMessage", "return oldvalue")
        new = chunk("repo_first", "code.ts", "sendMessage", "return newvalue")
        self.create_repository("repo_first", [old])
        self.store.reset("repo_first")
        self.store.transition("repo_first", RepositoryProcessingStatus.READY, indexed_documents=[new])
        self.pinecone.search_dense.return_value = [
            RetrievedDocument(create_vector_id(old), 0.9, 0.9, 0, 0, 0, old)
        ]
        self.assertEqual(self.retriever.search("repo_first", "oldvalue", top_k=1), [])
        self.assertEqual(self.retriever.search("repo_first", "newvalue", top_k=1)[0].document, new)
        self.assertTrue(self.store.delete("repo_first"))
        with self.database.connect() as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM repository_chunks_fts").fetchone()[0], 0)

    def test_overview_prefers_project_files_and_varies_sources(self):
        docs = [
            chunk("repo_first", "tests/helpers.py", "test_app", "test fixture"),
            chunk("repo_first", "README.md", "Project Overview", "Complete overview."),
            chunk("repo_first", "README.md", "Install", "Build instructions."),
            chunk("repo_first", "projectConfig.py", None, 'PROJECT_NAME = "Demo"'),
            chunk("repo_first", "src/main.go", "main", "func main() {}"),
        ]
        self.create_repository("repo_first", docs)
        paths = [hit.document.metadata["file_path"] for hit in self.retriever.overview("repo_first", limit=3)]
        self.assertEqual(paths, ["README.md", "projectConfig.py", "src/main.go"])
        self.pinecone.search_dense.assert_not_called()

    def test_scoped_followup_includes_definitions_missed_by_both_rankings(self):
        definitions = [
            chunk("repo_first", "lib/reader.ts", name, f"function {name}() {{}}")
            for name in ("buffered", "memoryMapped", "streamed")
        ]
        for definition in definitions:
            definition.metadata["chunk_type"] = "function"
        self.create_repository("repo_first", [
            *definitions, chunk("repo_first", "tests/readers.ts", "fixture", "reader strategy"),
        ])
        hits = self.retriever.search(
            "repo_first", "reader strategy", top_k=12, scope=SearchScope(file_path="lib/reader.ts"),
        )
        self.assertEqual({hit.vector_id for hit in hits}, {create_vector_id(d) for d in definitions})
        self.pinecone.search_dense.assert_called_once_with(
            "repo_first", "reader strategy", top_k=96, metadata_filter={"file_path": "lib/reader.ts"},
        )

    def test_symbol_scope_does_not_return_similarly_named_symbols(self):
        exact = chunk("repo_first", "core.py", "reset", "def reset(): pass")
        related = chunk("repo_first", "core.py", "resetAll", "def resetAll(): reset()")
        self.create_repository("repo_first", [exact, related])
        hits = self.retriever.search("repo_first", "reset", top_k=3, scope=SearchScope(symbol_name="reset"))
        self.assertEqual([hit.document for hit in hits], [exact])

    def test_large_file_keeps_ranked_definitions_that_appear_later(self):
        definitions = [
            chunk("repo_first", "core.py", name, f"def {name}(): pass")
            for name in ("first", "second", "readSettings")
        ]
        for line, definition in enumerate(definitions, start=1):
            definition.metadata.update(chunk_type="function", symbol_start_line=line)
        self.create_repository("repo_first", definitions)
        hits = self.retriever.search(
            "repo_first", "readSettings", top_k=2, scope=SearchScope(file_path="core.py"),
        )
        self.assertEqual(hits[0].document, definitions[-1])
