from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from app.models.code_chunk import CodeChunk
from app.rag.chunk_size_validator import split_oversized_chunk
from app.rag.document_processor import code_chunk_to_document
from app.rag.retrieval_text import build_document_embedding_text


class EmbeddingValidationError(RuntimeError):
    """Raised when an embedding implementation returns invalid vectors."""


def fit_chunks_to_embedding_budget(
    chunks: list[CodeChunk],
    *,
    count_tokens: Callable[[str], int],
    token_limit: int,
) -> list[CodeChunk]:
    """Check the complete embedding input, including its metadata header."""
    if token_limit <= 0:
        raise ValueError("The embedding token limit must be positive.")

    fitted: list[CodeChunk] = []
    for chunk in chunks:
        pending = [chunk]
        while pending:
            part = pending.pop()
            text = build_document_embedding_text(code_chunk_to_document(part))
            tokens = count_tokens(text)
            if tokens <= token_limit:
                fitted.append(part)
                continue

            content_length = len(part.content)
            if content_length <= 1 or not part.content.strip():
                raise EmbeddingValidationError(
                    f"The embedding token budget is too small for {part.file_path}."
                )
            # Use the native splitter for high-token text and recheck each piece.
            max_chars = max(1, int(content_length * min(0.75, token_limit / tokens)))
            pending.extend(reversed(split_oversized_chunk(part, max_chars, overlap_chars=0)))
    return fitted


def validate_pinecone_dimension(
    *,
    embedding_dimension: int,
    pinecone_dimension: int,
) -> None:
    if embedding_dimension != pinecone_dimension:
        raise EmbeddingValidationError(
            f"The local embedding model outputs {embedding_dimension} "
            f"dimensions, but PINECONE_INDEX_DIMENSION is "
            f"{pinecone_dimension}. They must match before index creation or "
            "vector upsert."
        )


@dataclass(frozen=True)
class EmbeddingSmokeTestResult:
    model_loaded: bool
    expected_dimension: int
    query_dimension: int
    document_dimensions: list[int]
    all_values_are_floats: bool


def validate_embedding_vectors(
    vectors: list[list[float]],
    *,
    expected_count: int,
    expected_dimension: int,
) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise EmbeddingValidationError(
            f"Expected {expected_count} embedding vectors, received "
            f"{len(vectors)}."
        )

    validated: list[list[float]] = []
    for index, vector in enumerate(vectors):
        if len(vector) != expected_dimension:
            raise EmbeddingValidationError(
                f"Embedding {index} has dimension {len(vector)}; expected "
                f"{expected_dimension}. The Pinecone index dimension must "
                "match the local model output dimension."
            )
        try:
            validated.append([float(value) for value in vector])
        except (TypeError, ValueError) as error:
            raise EmbeddingValidationError(
                f"Embedding {index} contains a non-numeric value."
            ) from error

    return validated


def run_embedding_smoke_test(
    embeddings: Embeddings,
    *,
    expected_dimension: int,
    query: str,
    documents: list[str],
) -> EmbeddingSmokeTestResult:
    query_vector = embeddings.embed_query(query)
    document_vectors = embeddings.embed_documents(documents)

    validate_embedding_vectors(
        [query_vector],
        expected_count=1,
        expected_dimension=expected_dimension,
    )
    validate_embedding_vectors(
        document_vectors,
        expected_count=len(documents),
        expected_dimension=expected_dimension,
    )

    all_values = query_vector + [
        value for vector in document_vectors for value in vector
    ]
    return EmbeddingSmokeTestResult(
        model_loaded=True,
        expected_dimension=expected_dimension,
        query_dimension=len(query_vector),
        document_dimensions=[len(vector) for vector in document_vectors],
        all_values_are_floats=all(
            isinstance(value, float) for value in all_values
        ),
    )
