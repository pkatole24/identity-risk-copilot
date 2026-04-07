# Identity Risk Copilot

Identity Risk Copilot is a local-first Python prototype for suspicious login triage. It combines hybrid risk scoring (deterministic rules + ML), policy-aware retrieval, policy-constrained action selection, and analyst-facing explanations in a Streamlit interface.

## What is included

- Deterministic risk engine for suspicious login and account takeover signals
- AI-first provider layer with local Ollama default plus OpenAI and mock adapters
- Local vector retrieval with FAISS-first behavior and a NumPy fallback
- Default retrieval uses expanded in-repo JSONL KB and expanded local vector index assets
- JSONL knowledge-base assets include prototype/demo policy records and placeholder-style entries for local testing and retrieval evaluation
- LangGraph workflow with a sequential fallback for constrained environments
- LLM-ranked action proposals with policy post-validation and deterministic fallback
- Structured explanation outputs with evidence-for/against and missing-information fields
- Seeded policies, case memory, synthetic login data, and evaluation scenarios
- Streamlit analyst UI, CLI entrypoint, and evaluation helpers

## Project layout

```text
identity-risk-copilot/
├── app/
├── data/
├── eval/
├── scripts/
├── src/
├── tests/
└── ui/
```

## Local setup

1. Create the project Conda environment:

```bash
conda create --solver classic --prefix .conda python=3.11
```

2. Install dependencies into that env:

```bash
.conda\python.exe -m pip install -r requirements.txt
.conda\python.exe -m pip install -e .
```

Alternative:

```bash
conda env create --file environment.yml --prefix .conda
```

3. Create a local `.env` file with provider settings (example below uses Ollama defaults).

## Local OSS model setup (Ollama)

1. Install and run Ollama: <https://ollama.com/>
2. Pull the default model:

```bash
ollama pull qwen2.5:7b-instruct
```

3. Keep the default provider settings in `.env`:

```bash
IDENTITY_COPILOT_PROVIDER=ollama
IDENTITY_COPILOT_CHAT_MODEL=qwen2.5:7b-instruct
IDENTITY_COPILOT_OLLAMA_BASE_URL=http://localhost:11434
```

If Ollama is unavailable, the app falls back to template explanations and continues running.

## Run the CLI

```bash
.conda\python.exe -m identity_risk_copilot.app.main --input data/demo_request.json
```

## Run the Streamlit app

```bash
.conda\python.exe -m streamlit run ui/streamlit_app.py
```

## Run tests

```bash
.conda\python.exe -m pytest -p no:cacheprovider
```

## Run evaluation

```bash
.conda\python.exe eval/metrics.py
```

## Design notes

- Risk scoring is hybrid (deterministic rules + ML), while the LLM assists decision ranking and explanation generation under policy guardrails.
- Retrieval provides policy and precedent context for decisioning and explanation.
- The decision layer always enforces hard policy constraints before choosing an action.
- Analyst overrides are stored under `data/overrides/` for later case-memory expansion.
