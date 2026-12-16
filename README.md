# Iris approval audit

An approval can be easy to remember and hard to substantiate. This Streamlit app asks the same question of three sets of records and checks whether each answer quotes both the original decision and its condition. Examples include a service credit for one invoice, a migration held because two retention periods conflict, and a supervised vendor session with an unapproved extension.

## Run locally

Use Python 3.11+ and run these commands from the project directory:

```sh
python -m venv .venv
# Activate the environment: .venv\Scripts\Activate.ps1 on Windows, source .venv/bin/activate on Unix
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8505
```

Open [the local comparison](http://127.0.0.1:8505). The default reader needs no service credentials. The tokenizer downloads its vocabulary on first use and caches it for subsequent offline runs.

```sh
python -m unittest discover -v
python audit.py
```

The second command reports totals for the fifteen questions. Ten distinct, synthetic twelve-message conversations each record a decision and a condition. Five additional questions paraphrase earlier requests. Every strategy receives the same prompt template, question and answering engine.

| Context | What the reader receives |
| --- | --- |
| All extracted facts | Every decision summary across the ten sessions. In live mode these are the extracted Iris memories that point back to the fixture sessions. |
| Full history | All 120 original messages in conversation order within each session. |
| Facts + linked sessions | Matching facts and the full original conversation for each distinct source session. |

The local reader recognizes the fixture project names, extracts explicitly labeled decisions and conditions, and leaves the evidence empty when it only has a summary. This deterministic baseline exercises the comparison and evidence checks. The live mode uses semantic recall and model generation.

An answer earns the decision point when its verdict matches the fixture. Each required quote must match an entire original message verbatim and be present in the context actually supplied. A complete evidence set requires both quotes and zero unsupported citations. The local token counts measure the two message bodies using `o200k_base`. Live counts use OpenRouter's reported prompt usage, including provider overhead. Neither measure includes the cost of extracting or indexing memories.

## Redis Iris and OpenRouter

1. Create a dedicated Redis Agent Memory store with automatic extraction. For this experiment set session retention to 90 days, long-term retention to 365 days, and extraction cadence to 60 seconds. Disable automatic summarization so the original quotations remain available. [Redis Agent Memory quickstart](https://redis.io/docs/latest/develop/ai/context-engine/agent-memory/quickstart/)
2. Add the following values to a local `.env` file, or supply the variables in the shell. The Iris URL is the HTTPS data-plane base address. Choose an answering model that supports structured JSON output. [OpenRouter chat completions](https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request)
3. Run `python audit.py --seed` once to upload the synthetic conversations. The upload resumes a matching partial transcript. Allow the store time to extract facts from all ten sessions. Keep the corpus and store fixed while comparing results.
4. Start Streamlit, select **Redis Iris + OpenRouter**, choose a question and click **Compare with live services**. Each comparison makes three model calls. The app restricts recall to the fixture owner, takes up to three matching memories and follows their references to the original sessions. Check the displayed quotes against the expandable reference.

To measure all fifteen questions with the configured services, run `python audit.py --live-benchmark` after extraction finishes. This makes 45 OpenRouter calls and reports the provider's input-token totals, correct decisions, complete evidence sets, and recovered quotes per strategy.

```dotenv
IRIS_AGENT_MEMORY_URL=
IRIS_AGENT_MEMORY_STORE_ID=
IRIS_AGENT_MEMORY_API_KEY=
OPENROUTER_API_KEY=
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

## Data flow

```mermaid
flowchart LR
    C[Synthetic conversations] --> S[Session transcripts]
    S --> E[Extracted facts with session IDs]
    E --> F[All facts]
    S --> H[Full history]
    E --> R[Query matching facts]
    R --> L[Matched facts and source sessions]
    S --> L
    F --> A[Shared answering engine]
    H --> A
    L --> A
    A --> V[Verify decision and original quotations]
    V --> UI[Compare evidence and input tokens]
```

## Code map

| File | Responsibility |
| --- | --- |
| `app.py` | Renders three side-by-side comparisons, the answer key and the local benchmark. Live calls run only when requested. |
| `corpus.py` | Defines the ten synthetic transcripts, fifteen questions, expected decisions and their two required source passages. |
| `audit.py` | Selects context, runs the local reader, constructs shared prompts, verifies quoted evidence, counts tokens and exposes the benchmark and live seed commands. |
| `providers.py` | Uploads fixture events, reads Iris transcripts, searches extracted memories and requests structured decisions and token usage from OpenRouter. |
| `test_audit.py` | Checks corpus integrity, retrieval, grading, unsupported quotes and switching questions in Streamlit. |
| `test_providers.py` | Exercises the provider request and response contracts using local test doubles. |
| `requirements.txt` | Declares the UI, tokenizer, HTTP and environment configuration dependencies. |
| `.gitignore` | Excludes credentials, virtual environments, caches and generated artifacts. |
