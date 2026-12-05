# Codebase Intelligence Assistant

Codebase Intelligence Assistant is a web app for exploring public GitHub repositories. Paste a repository URL, wait for it to be indexed, then ask questions about how the code works. Answers stream into the chat after verification, with citations that open the relevant file excerpts and line ranges. Each repository has its own chat and search index.

## Why I built it

I built this project to learn how **retrieval-augmented generation (RAG)** works end to end. The idea was to take a public GitHub repository, split its files into meaningful chunks, generate embeddings, and index those chunks so I could ask questions about the code. Building the whole pipeline let me see how decisions about chunking and retrieval affect the evidence the model receives.

I also wanted to explore **agentic RAG** by having the assistant check whether the first search found enough evidence, refine the query when something was missing, and verify the answer against the code before showing it.

## Application screenshots

The screenshots show a local demo using an example public repository.

**Add a repository**

![The Analyze repository screen with a GitHub URL field and an example source citation](docs/screenshots/analyze-repository.jpg)

**Read an answer and open its source**

![Repository chat with a cited answer and its line-numbered source excerpt open](docs/screenshots/chat-with-source.jpg)

**Browse the repository**

![Repository overview showing file counts, the searchable file tree, and a language breakdown](docs/screenshots/repository-overview.jpg)

## How the RAG pipeline works

```mermaid
flowchart TD
    subgraph Indexing[Repository indexing]
        Repo["Clone and scan the public repository"] --> Chunks["Create structure-aware chunks with file and line metadata"]
        Chunks --> FTS["SQLite FTS5 keyword index"]
        Chunks --> Embed["Embed chunks locally with Qwen"]
        Embed --> Pinecone["Pinecone vector index"]
    end

    subgraph Answering[Agentic question answering]
        Question["Question and conversation context"] --> Plan["Split clearly separate questions for retrieval"]
        Plan --> Search["Search the active repository"]
        Search --> BM25["BM25 keyword search"]
        Search --> Vector["Qwen query embedding and cosine search"]
        BM25 --> RRF["Combine ranked results with RRF"]
        Vector --> RRF
        RRF --> Draft["Agent reviews excerpts and drafts cited claims"]
        Draft -->|Draft ready| Verify{"Do the citations support the answer?"}
        Draft -->|Missing evidence| Retry{"Useful retry available?"}
        Verify -->|Yes| Answer["Stream the verified answer and citations"]
        Verify -->|No| Retry
        Retry -->|Yes| Refine["Refine the query or scope it to a file or symbol"]
        Refine --> Search
        Retry -->|No| Abstain["Say the answer could not be verified"]
    end

    FTS -.-> BM25
    Pinecone -.-> Vector
```

The backend uses LangChain’s `create_agent` to give one **Gemini-powered agent** a read-only tool for refining repository searches. The agent uses one system prompt that covers grounding, search refinement, drafting, and verification. The backend allows up to three searches per question. When it detects two clearly separate questions in one message, it searches each part before drafting and reserves the third search for a missing fact. **Reciprocal Rank Fusion (RRF)** combines BM25 and cosine rankings for each search. The agent sees evidence from both parts within the same context limit and answers the original question. A separate verification pass checks the draft before streaming using the same system prompt.

Chat context helps resolve follow-ups such as “Explain it in detail.” The system retains the latest three question-and-answer exchanges and uses LangChain’s `SummarizationMiddleware` to compact older turns when the history crosses a threshold. SQLite keeps the full transcript and a rolling summary. Current repository excerpts supply the evidence for new answers. [LangChain short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory#summarize-messages)

## Why Qwen3-Embedding-4B (Q4_K_M)?

I chose **Qwen3-Embedding-4B** for its balance of code retrieval quality, natural-language understanding, and the ability to run locally.

- **Strong semantic understanding.** The model is designed for natural-language and code retrieval, so it can help match a plain-English question to relevant functions, classes, and code snippets. [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B)
- **Local deployment.** The Q4_K_M GGUF version reduces storage and memory needs. The app embeds repository chunks and search queries on my machine without calling a hosted embedding API. [Official model file](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/blob/main/Qwen3-Embedding-4B-Q4_K_M.gguf)
- **Long context window.** The model supports up to **32K tokens**, which gives it room to handle larger code sections and technical documentation when needed. This project uses a **4,096-token context** by default and caps individual chunk inputs at **800 tokens**. [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B)
- **Instruction-aware embeddings.** I add a short instruction to each search query telling the model to look for repository code, configuration, and documentation that can answer the question. [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B)

### Why Q4_K_M?

I chose Q4_K_M to reduce storage and memory requirements while retaining useful code retrieval quality. The download is about **2.5 GB**, and the app can keep some model layers on the CPU when GPU memory is limited. That makes a 4-billion-parameter model practical for local embedding on a **4 GB GPU** setup. [Official model file](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/blob/main/Qwen3-Embedding-4B-Q4_K_M.gguf) · [GPU offload settings](https://llama-cpp-python.readthedocs.io/en/latest/api-reference/#llama_cpp.Llama.__init__)

## Structure-aware chunking

**Structure-aware chunking** splits code at meaningful boundaries such as functions, methods, and classes. Fixed-size chunking splits by character or token count and can cut through a function. Keeping related code together makes the retrieved excerpt easier to understand and cite.

I used **Tree-sitter**, a library that parses source code into a syntax tree, to find those boundaries. The indexer extracts code units with their file paths and line ranges. It splits large chunks further when needed to fit the embedding budget. [Tree-sitter documentation](https://tree-sitter.github.io/tree-sitter/)

- **Source languages** include Python, Java, JavaScript and JSX, TypeScript and TSX, C and C++ (including headers), C#, Go, Rust, PHP, Ruby, Kotlin (including `.kts`), Swift, and shell scripts (`.sh`).
- **Other supported formats** include HTML, JSP, CSS, SCSS, SQL, Markdown, JSON, YAML, XML, and TOML, plus common project files such as `Dockerfile`, `Makefile`, `pom.xml`, and Gradle configuration.

## Tech stack

| Layer | Technology |
| --- | --- |
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI, Uvicorn, Tree-sitter |
| Databases | Pinecone, SQLite with FTS5 |
| AI | Qwen3-Embedding-4B (Q4_K_M GGUF), `llama-cpp-python`, Gemini, LangChain |

## Run locally

These commands use Windows PowerShell. The setup uses Git, Python 3.12, Node.js 22 or newer, and API keys for Pinecone and Gemini.

Run these commands from the project root to prepare the backend.

```powershell
Set-Location backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Download the [Q4_K_M GGUF file](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q4_K_M.gguf?download=true) (about 2.5 GB) and save it as `backend/models/embeddings/Qwen3-Embedding-4B-Q4_K_M.gguf`. Keep `EMBEDDING_DIMENSION` and `PINECONE_INDEX_DIMENSION` at `2560`, and use the `cosine` metric for the Pinecone index.

In `backend/.env`, set `PINECONE_ENABLED=true` and `GEMINI_ENABLED=true` and fill in `PINECONE_API_KEY` and `GEMINI_API_KEY`. Set `GEMINI_MODEL` to a model your API key can access. For CUDA, point `EMBEDDING_CUDA_DLL_DIRECTORY` at your CUDA `bin` folder and use a CUDA-enabled `llama-cpp-python` build. For CPU inference, remove the CUDA directory entry and set `EMBEDDING_N_GPU_LAYERS=0`.

Start the backend from `backend/`.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal at the project root, start the frontend.

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open [the local app](http://localhost:5173), then paste a public GitHub repository URL. Embeddings run locally. Pinecone stores vectors and searchable chunk metadata, and Gemini receives selected repository excerpts for answering and verification.
