# Azure OpenAI + Semantic Kernel RAG (C#)

A small but complete **Retrieval-Augmented Generation** application written in
**C# / .NET 8**, using **Microsoft Semantic Kernel** and **Azure OpenAI**. It
ingests a folder of documents, embeds them into a vector store, and answers
questions grounded in those documents (with source citations).

This project was built as a focused portfolio piece to demonstrate the exact
stack that Dubai enterprise-AI roles ask for — **Azure OpenAI Service, Semantic
Kernel, embeddings, RAG, and vector search** — on top of a standard .NET
codebase.

---

## What it does

```
                  INGEST (once)                           ASK (per question)
  ┌──────────────┐   ┌────────┐   ┌──────────────┐    ┌──────────────┐  ┌─────────────┐
  │ .md / .txt   │ → │ chunk  │ → │ Azure OpenAI │ →  │  in-memory   │  │  question   │
  │ documents    │   │ text   │   │ embeddings   │    │ vector store │  └──────┬──────┘
  └──────────────┘   └────────┘   └──────────────┘    └──────┬───────┘         │
                                                             │      cosine search (top-K)
                                                             ▼                 │
                                              ┌──────────────────────────┐     │
                                              │ top-K chunks + question   │ ◄───┘
                                              │  →  Azure OpenAI chat     │
                                              │  →  grounded, cited answer│
                                              └──────────────────────────┘
```

The model is instructed to answer **only** from the retrieved context and to say
so when the answer isn't in the documents — the core technique for reducing
hallucination in enterprise RAG.

---

## Project layout

The repo contains **two runnable apps that share one set of services**:

| File | Purpose |
|------|---------|
| `Program.cs` | **Console app** — config, kernel setup, interactive Q&A loop |
| `Services/RagService.cs` | Ingest → chunk → embed; retrieve → prompt → answer (shared) |
| `Services/InMemoryVectorStore.cs` | Stores embeddings; cosine-similarity search (shared) |
| `api/Program.cs` | **ASP.NET Core Web API** — REST endpoints over the same `RagService` |
| `api/SemanticKernelRag.Api.http` | Ready-to-run example requests |
| `data/*.md` | Fictional sample documents to query |
| `appsettings.json` | Endpoint / deployment names (key goes in an env var) |

The Web API project links the **same** `RagService` and `InMemoryVectorStore`
source files rather than copying them, so there is a single implementation
behind both front-ends.

---

## Prerequisites

1. **.NET 8 SDK** — https://dotnet.microsoft.com/download
2. **An Azure OpenAI resource** with two deployments:
   - a **chat** model, e.g. `gpt-4o-mini`
   - an **embedding** model, e.g. `text-embedding-3-small`

   (Create these in the Azure AI Foundry / Azure OpenAI Studio "Deployments" page.
   Note the **deployment names** — they may differ from the model names.)

---

## Setup & run

```bash
# 1. Provide your Azure OpenAI endpoint + key via environment variables
#    (preferred over editing appsettings.json so no secret is committed).
export AZURE_OPENAI_ENDPOINT="https://YOUR-RESOURCE.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-key-here"

# 2. (Optional) override deployment names if yours differ from the defaults
export AzureOpenAI__ChatDeployment="gpt-4o-mini"
export AzureOpenAI__EmbeddingDeployment="text-embedding-3-small"

# 3. Restore, build, run
dotnet run
```

> The double underscore (`AzureOpenAI__ChatDeployment`) is how .NET maps an
> environment variable to a nested config key. On Windows PowerShell use
> `$env:AZURE_OPENAI_ENDPOINT="..."`.

### Example session

```
Ingested 7 chunk(s) from 2 file(s).

RAG ready. Ask a question about the sample company docs (type 'exit' to quit).

You: How many vacation days do employees get?

Assistant: Full-time employees receive 25 days of paid annual vacation per
calendar year, and up to 10 unused days can be carried over [Source 1].

You: Does the RoboVac X1 work on carpet?

Assistant: Yes — it works on low- to medium-pile carpet and automatically
increases suction when it detects carpet, but it is not recommended for
high-pile or shag rugs over 2 cm [Source 1].
```

---

## Run the Web API

Same Azure OpenAI environment variables as above, then:

```bash
cd api
dotnet run
```

Open **http://localhost:5080** for the Swagger UI (the exact port is printed on
startup), or use `api/SemanticKernelRag.Api.http` in VS / VS Code.

### Endpoints

| Method & path | Body | Returns |
|---------------|------|---------|
| `GET /health` | — | `{ status, indexedChunks }` |
| `POST /documents` | `{ "text": "...", "source": "name.md" }` | chunks added + total |
| `POST /ask` | `{ "question": "...", "topK": 4 }` | grounded answer **+ cited sources with scores** |

```bash
# Ask a question
curl -s http://localhost:5080/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How many vacation days do employees get?"}'
```

```jsonc
{
  "answer": "Full-time employees receive 25 days of paid annual vacation ... [Source 1].",
  "sources": [
    { "source": "employee-handbook.md", "score": 0.86, "preview": "Full-time employees receive 25 days ..." }
  ]
}
```

The bundled sample documents are ingested automatically at startup; `POST
/documents` lets you add more at runtime.

---

## How this maps to the job descriptions

Recruiters and interviewers can connect each part of this repo to the common
Dubai AI-engineering stack:

| JD requirement | Where it shows up here |
|----------------|------------------------|
| Azure OpenAI Service | `AddAzureOpenAIChatCompletion` / `AddAzureOpenAITextEmbeddingGeneration` in `Program.cs` |
| Semantic Kernel | Kernel setup and chat orchestration |
| Embeddings & vector search | `InMemoryVectorStore` cosine similarity |
| RAG / grounding | `RagService.AskAsync` context-only prompting with citations |
| Prompt engineering | System + user prompt design in `RagService` |
| .NET / C# / clean architecture | The whole codebase (your existing strength) |

---

## Next steps (to deepen the project)

These are natural extensions — each one maps to another keyword in the JDs:

1. **Swap the vector store for a real database.** Replace `InMemoryVectorStore`
   with **pgvector** (Postgres), **Qdrant**, or **Azure AI Search**. The
   `Search` method is the only thing that needs to change.
2. **Web API — done.** See `api/` for the ASP.NET Core minimal API with
   `POST /documents` and `POST /ask` over the same `RagService`. Natural
   follow-ups: streaming responses, auth, and a `Dockerfile` for container
   deployment.
3. **Add an agent / tool-calling.** Register a Semantic Kernel function (e.g.
   "look up an order") and let the model call it — the "agentic AI" the JDs want.
4. **Add evaluation.** Log questions, retrieved chunks, and answers; score
   groundedness. This demonstrates the "evals / observability" requirement.
5. **Token-aware chunking with overlap** for better retrieval quality.

---

## Notes

- Pinned to **Semantic Kernel 1.32.0**. The embedding abstraction
  (`ITextEmbeddingGenerationService`) is marked *experimental* in SK 1.x, which
  is why `SKEXP0001`/`SKEXP0010` are suppressed in the `.csproj`. Newer SK
  versions also offer the `Microsoft.Extensions.AI` `IEmbeddingGenerator`
  abstraction; either works.
- No secrets are committed. `appsettings.json` ships with empty
  `Endpoint`/`ApiKey` values; supply them via environment variables (or
  `dotnet user-secrets`).
