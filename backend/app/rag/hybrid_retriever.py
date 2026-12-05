from collections.abc import Iterable
from dataclasses import dataclass, replace
import json
from pathlib import PurePosixPath
import re
import sqlite3

from langchain_core.documents import Document

from app.persistence.sqlite_database import SQLiteDatabase
from app.rag.retrieval_trace import RetrievalTrace, describe_hits
from app.rag.retrieval_text import QUERY_STOP_WORDS, tokenize_text
from app.vectorstores.pinecone_vector_store import PineconeVectorStore, RetrievedDocument


WORD = re.compile(r"[^\W_]+")
RRF_CONSTANT = 60
OVERVIEW_MANIFESTS = {
    "cargo.toml", "composer.json", "go.mod", "package.json", "pipfile",
    "pom.xml", "pyproject.toml", "setup.cfg", "setup.py", "pubspec.yaml",
}
OVERVIEW_WORDS = re.compile(r"^(?:project|repo(?:sitory)?|app)(?:[-_]?)(?:params|config|info|metadata|settings)$")
DEFINITION_TYPES = {
    "class", "class_context", "constructor", "function", "interface",
    "method", "module", "record", "struct", "trait", "type_alias",
}


@dataclass(frozen=True)
class SearchScope:
    file_path: str = ""
    symbol_name: str = ""


class RepositoryIndexUnavailable(RuntimeError):
    """The active repository index cannot supply a consistent snapshot."""


def write_lexical_index(
    connection: sqlite3.Connection,
    repository_id: str,
    documents: Iterable[tuple[str, Document]],
) -> None:
    connection.execute(
        "DELETE FROM repository_lexical_indexes WHERE repository_id = ?", (repository_id,)
    )
    connection.execute(
        "INSERT INTO repository_lexical_indexes VALUES (?)", (repository_id,)
    )
    connection.executemany(
        """INSERT INTO repository_chunks_fts
           (repository_id, chunk_id, content, identifiers, metadata)
           VALUES (?, ?, ?, ?, ?)""",
        (
            (
                repository_id,
                chunk_id,
                document.page_content,
                _identifiers(document),
                json.dumps(document.metadata, ensure_ascii=False),
            )
            for chunk_id, document in documents
        ),
    )


def _identifiers(document: Document) -> str:
    metadata = document.metadata
    names = f"{metadata.get('file_path') or ''} {metadata.get('symbol_name') or ''}"
    return " ".join([names, *sorted(tokenize_text(names))])


class HybridRetriever:
    def __init__(self, database: SQLiteDatabase, vector_store: PineconeVectorStore, *,
                 candidate_multiplier: int, max_documents: int) -> None:
        self._database = database
        self._vector_store = vector_store
        self._candidate_multiplier = candidate_multiplier
        self._max_documents = max_documents

    def repository_revision(self, repository_id: str) -> str | None:
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT status, updated_at FROM repositories WHERE repository_id = ?",
                (repository_id,),
            ).fetchone()
        if row is None:
            return None
        if row["status"] != "ready":
            raise RepositoryIndexUnavailable("Repository is no longer ready for retrieval.")
        return row["updated_at"]

    def search(
        self, repository_id: str, query: str, *, top_k: int, scope: SearchScope | None = None,
        trace: RetrievalTrace | None = None,
    ) -> list[RetrievedDocument]:
        revision = self.repository_revision(repository_id)
        limit = min(100, max(top_k, top_k * self._candidate_multiplier))
        filters = _scope_filters(scope)
        vector_options = {"metadata_filter": filters} if filters else {}
        if revision is None:
            # Existing development-only namespaces do not have a SQLite owner.
            hits = self._vector_store.search_dense(
                repository_id, query, top_k=top_k, **vector_options,
            )
            if trace:
                trace.log("dense_only", hits=describe_hits(hits))
            return hits
        self._ensure_lexical_index(repository_id, revision)
        lexical = self._search_lexical(repository_id, query, limit, filters)
        dense = self._vector_store.search_dense(
            repository_id, query, top_k=limit, **vector_options,
        )
        dense = self._keep_current_chunks(repository_id, dense)
        ranked = _fuse(dense, lexical, limit)
        if trace:
            trace.log("bm25_ranked", hits=describe_hits(lexical, score_field="lexical_score"))
            trace.log("vector_ranked", hits=describe_hits(dense, score_field="vector_score"))
            trace.log("rrf_ranked", hits=describe_hits(ranked))
        if scope and scope.file_path:
            definitions = self._file_definitions(repository_id, filters, top_k + 1)
            if trace:
                trace.log("scoped_definitions", hits=describe_hits(definitions))
            if definitions and len(definitions) <= top_k:
                # Small files can contribute every definition. Keep normal RRF
                # ranking in large files so late definitions can still win.
                definition_ids = {hit.vector_id for hit in definitions}
                ranked_definitions = [hit for hit in ranked if hit.vector_id in definition_ids]
                covered = {hit.vector_id for hit in ranked_definitions}
                return _unique_hits(
                    [*ranked_definitions,
                     *(hit for hit in definitions if hit.vector_id not in covered),
                     *ranked],
                    top_k,
                )
        return ranked[:top_k]

    def overview(self, repository_id: str, *, limit: int) -> list[RetrievedDocument]:
        revision = self.repository_revision(repository_id)
        if revision is None:
            return []
        self._ensure_lexical_index(repository_id, revision)
        with self._database.connect() as connection:
            repository = connection.execute(
                "SELECT repository_name FROM repositories WHERE repository_id = ?",
                (repository_id,),
            ).fetchone()
            rows = connection.execute(
                """SELECT chunk_id, content, metadata, 0.0 AS rank_score
                   FROM repository_chunks_fts
                   WHERE repository_chunks_fts MATCH ? AND repository_id = ?
                   ORDER BY CAST(json_extract(metadata, '$.symbol_start_line') AS INTEGER),
                            chunk_id""",
                (_repository_filter(repository_id), repository_id),
            )
            name_terms = tokenize_text(repository["repository_name"]) if repository else set()
            candidates: dict[str, tuple[int, RetrievedDocument]] = {}
            for row in rows:
                metadata = json.loads(row["metadata"])
                path = str(metadata.get("file_path", ""))
                priority = _overview_priority(path, metadata, name_terms)
                if priority is None:
                    continue
                if path not in candidates or priority < candidates[path][0]:
                    candidates[path] = (priority, _row_hit(row, metadata))
        ordered = sorted(
            candidates.values(),
            key=lambda item: (item[0], item[1].document.metadata["file_path"]),
        )
        return [hit for _, hit in ordered[:limit]]

    def _file_definitions(
        self, repository_id: str, filters: dict[str, str], limit: int,
    ) -> list[RetrievedDocument]:
        conditions, parameters = _lexical_scope(filters)
        with self._database.connect() as connection:
            rows = connection.execute(
                """SELECT chunk_id, content, metadata, 0.0 AS rank_score
                   FROM repository_chunks_fts
                   WHERE repository_chunks_fts MATCH ? AND repository_id = ?"""
                + conditions,
                (_repository_filter(repository_id), repository_id, *parameters),
            )
            hits = []
            for row in rows:
                metadata = json.loads(row["metadata"])
                if metadata.get("chunk_type") in DEFINITION_TYPES and metadata.get("symbol_name"):
                    hits.append(_row_hit(row, metadata))
        hits.sort(key=lambda hit: (
            hit.document.metadata.get("chunk_type") == "method",
            hit.document.metadata.get("symbol_start_line") or 0,
        ))
        unique = {}
        for hit in hits:
            metadata = hit.document.metadata
            key = (metadata["symbol_name"], metadata.get("symbol_start_line"))
            unique.setdefault(key, hit)
        return list(unique.values())[:limit]

    def _keep_current_chunks(
        self, repository_id: str, dense: list[RetrievedDocument],
    ) -> list[RetrievedDocument]:
        if not dense:
            return []
        placeholders = ", ".join("?" for _ in dense)
        with self._database.connect() as connection:
            current_ids = {
                row["chunk_id"]
                for row in connection.execute(
                    f"""SELECT chunk_id FROM repository_chunks_fts
                        WHERE repository_chunks_fts MATCH ? AND repository_id = ?
                        AND chunk_id IN ({placeholders})""",
                    (_repository_filter(repository_id), repository_id,
                     *(hit.vector_id for hit in dense)),
                )
            }
        return [hit for hit in dense if hit.vector_id in current_ids]

    def _ensure_lexical_index(self, repository_id: str, revision: str) -> None:
        with self._database.connect() as connection:
            if _has_index(connection, repository_id):
                return
            expected = connection.execute(
                "SELECT indexed_document_count FROM repositories WHERE repository_id = ?",
                (repository_id,),
            ).fetchone()
        documents = list(self._vector_store.list_indexed_documents(
            repository_id, max_documents=self._max_documents
        ))
        if expected is None or expected[0] not in (None, len(documents)):
            raise RepositoryIndexUnavailable(
                "The existing vector index is incomplete. Re-index the repository."
            )
        with self._database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT updated_at FROM repositories WHERE repository_id = ? AND status = 'ready'",
                (repository_id,),
            ).fetchone()
            if current is None or current[0] != revision:
                raise RepositoryIndexUnavailable(
                    "Repository changed during keyword backfill. Retry the question."
                )
            if not _has_index(connection, repository_id):
                write_lexical_index(connection, repository_id, documents)

    def _search_lexical(
        self, repository_id: str, query: str, limit: int, filters: dict[str, str],
    ) -> list[RetrievedDocument]:
        words = [word.lower() for word in WORD.findall(query)]
        terms = list(dict.fromkeys([*words, *sorted(tokenize_text(query))]))
        terms = [term for term in terms if term not in QUERY_STOP_WORDS][:32]
        if not terms:
            return []
        # Only tokenized words enter the FTS expression, so question text cannot
        # introduce FTS operators or column filters.
        term_expression = " OR ".join(f'"{term}"' for term in terms)
        expression = (
            f'{_repository_filter(repository_id)} '
            f'AND {{content identifiers}} : ({term_expression})'
        )
        conditions, parameters = _lexical_scope(filters)
        with self._database.connect() as connection:
            rows = connection.execute(
                """SELECT chunk_id, content, metadata,
                          bm25(repository_chunks_fts, 0, 0, 1.0, 3.0, 0) AS rank_score
                   FROM repository_chunks_fts
                   WHERE repository_chunks_fts MATCH ? AND repository_id = ?"""
                + conditions + " ORDER BY rank_score, chunk_id LIMIT ?",
                (expression, repository_id, *parameters, limit),
            ).fetchall()
        return [_row_hit(row, json.loads(row["metadata"])) for row in rows]


def _overview_priority(path: str, metadata: dict, name_terms: set[str]) -> int | None:
    file = PurePosixPath(path.casefold())
    depth = len(file.parts)
    if not depth or depth > 3:
        return None
    if file.stem in {"readme", "overview", "introduction"} or file.stem.startswith("readme."):
        return depth
    if file.name in OVERVIEW_MANIFESTS or OVERVIEW_WORDS.fullmatch(file.stem):
        return 3 + depth
    symbol = str(metadata.get("symbol_name") or "").casefold()
    if file.stem in {"main", "__main__", "index", "app"} or file.stem in name_terms or symbol == "main":
        return 6 + depth - int(symbol == "main")
    return None


def _scope_filters(scope: SearchScope | None) -> dict[str, str]:
    if scope is None:
        return {}
    return {key: value for key, value in (
        ("file_path", scope.file_path), ("symbol_name", scope.symbol_name),
    ) if value}


def _lexical_scope(filters: dict[str, str]) -> tuple[str, tuple[str, ...]]:
    conditions = ""
    if "file_path" in filters:
        conditions += " AND json_extract(metadata, '$.file_path') = ?"
    if "symbol_name" in filters:
        conditions += " AND json_extract(metadata, '$.symbol_name') = ?"
    return conditions, tuple(filters.values())


def _row_hit(row: sqlite3.Row, metadata: dict) -> RetrievedDocument:
    return RetrievedDocument(
        vector_id=row["chunk_id"], score=0.0, vector_score=0.0,
        lexical_score=-row["rank_score"], exact_match_score=0.0,
        structural_score=0.0, document=Document(page_content=row["content"], metadata=metadata),
    )


def _unique_hits(hits: list[RetrievedDocument], limit: int) -> list[RetrievedDocument]:
    unique = {}
    for hit in hits:
        unique.setdefault(hit.vector_id, hit)
    return list(unique.values())[:limit]


def _has_index(connection: sqlite3.Connection, repository_id: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM repository_lexical_indexes WHERE repository_id = ?", (repository_id,)
    ).fetchone() is not None


def _repository_filter(repository_id: str) -> str:
    escaped = repository_id.replace('"', '""')
    return f'repository_id : "{escaped}"'


def _fuse(
    dense: list[RetrievedDocument], lexical: list[RetrievedDocument], top_k: int,
) -> list[RetrievedDocument]:
    hits: dict[str, RetrievedDocument] = {}
    scores: dict[str, float] = {}
    for results in (dense, lexical):
        seen: set[str] = set()
        for rank, hit in enumerate(results, start=1):
            chunk_id = hit.vector_id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_CONSTANT + rank)
            previous = hits.get(chunk_id)
            hits[chunk_id] = (
                replace(previous, lexical_score=hit.lexical_score)
                if previous is not None else hit
            )
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [replace(hits[chunk_id], score=scores[chunk_id]) for chunk_id in ordered[:top_k]]
