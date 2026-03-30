# NYC School Access Decision Assistant

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://nycschoolaccessdecisionassistant-paolorivaslegua.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-132841?style=flat-square&logo=github&logoColor=white)](https://github.com/paolorivaslegua/NYC_school_access_decision_assistant)

A local Python + Streamlit decision-support app that recommends NYC `NTA` areas for `K-5` families using real public data, structured scoring, and grounded policy explanations.

Live links:

- App: [nycschoolaccessdecisionassistant-paolorivaslegua.streamlit.app](https://nycschoolaccessdecisionassistant-paolorivaslegua.streamlit.app/)
- Code: [github.com/paolorivaslegua/NYC_school_access_decision_assistant](https://github.com/paolorivaslegua/NYC_school_access_decision_assistant)

The project is designed around one hard rule:

- structured logic ranks areas
- RAG retrieves official policy context
- the model explains tradeoffs only after ranking

## Why This Project Is Interesting

Most school-search demos collapse into a chatbot. This one does not.

It combines:

- real NYC public datasets
- a transparent scoring engine
- a map-first consumer-style UI
- a constrained RAG layer with citations
- local-first AI options with zero required API spend

## Quick Assessment

If you are reviewing this project for hiring, portfolio, or architecture quality, this is the fastest path:

1. Run the pipeline.
2. Launch the Streamlit app.
3. Search for a family profile.
4. Confirm that ranking appears immediately before any LLM step.
5. Click `Add grounded policy notes` on one recommendation.
6. Check that policy notes include citations and retrieved source text.
7. Click `Compare selected areas` and confirm the comparison explains tradeoffs without changing the ranking.

Commands:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
python -m src.pipeline
./scripts/start_ollama_local.sh
streamlit run src/app.py
```

Latest verified local run:

- `school_master`: `2,130` rows
- `area_grade_table`: `1,572` rows
- sample recommendations: `5`
- semantic retrieval: local `all-MiniLM-L6-v2`
- generated policy notes: local `gemma3:4b` via Ollama

## Screenshots

### Tell Us What Matters

![User input form and introductory view](docs/assets/tell_us_what_matters.png)

The app opens with a guided family-input flow that captures budget, borough preferences, commute tolerance, grade, and support priorities.

### Map View

![Map view of ranked neighborhood proxies](docs/assets/map_view.png)

The results layer includes a map-first view so users can interpret fit geographically rather than only through abstract district labels.

### Recommendation Card

![Example recommendation card](docs/assets/recomendation_1.png)

Each recommendation card combines fit, reasons, tradeoffs, example schools, and grounded policy context in one place.

## What The App Does

- builds a `school_master` table for NYC public and charter schools serving `K-5`
- builds an `NTA x grade` area recommendation table
- scores areas using affordability, quality, class size, density, support, commute proxy, and charter access
- returns top-fit areas for a family profile
- shows map-linked recommendation cards
- retrieves official NYC policy context
- generates grounded policy notes and area comparisons with citations

## Product Guardrails

- no synthetic data in ranking
- no LLM ranking of schools or areas
- no admissions guarantees
- `NTA` is treated as an area proxy, not an exact attendance-zone promise
- charter access is modeled as opportunity, not lottery success
- commute is a centroid-based proxy, not routed trip time
- ELL and special-education indicators are broad public-data proxies, not service guarantees

## Architecture

### 1. Structured Ranking Layer

The ranking engine is deterministic.

Core outputs:

- [school_master.csv](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/data/processed/school_master.csv)
- [district_context.csv](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/data/processed/district_context.csv)
- [area_grade_table.csv](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/data/processed/area_grade_table.csv)

Main source families:

- NYC Planning `2020 NTA` geography
- NYC Open Data school locations and school points
- school district boundaries
- NYCPS / InfoHub school quality, attendance, test results, demographics, and class size files
- ACS rent data used as an affordability proxy

### 2. RAG Layer

The policy corpus uses official NYCPS / NYC pages only.

Topics:

- district summaries
- school quality guidance
- diversity in admissions
- charter rules
- ELL and language access
- special education settings and supports

Chunking is section-aware in [src/chunking.py](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/src/chunking.py#L64), and retrieval combines:

- semantic search through Chroma
- lexical fallback from local chunk files
- merged ranking of both

### 3. Explanation Layer

The model never ranks.

It receives:

- user preferences
- structured recommendation facts
- retrieved policy chunks

It can return only:

- `grounded_summary`
- `policy_notes`
- `citations`

Citations are validated against actually retrieved chunks in [src/explain.py](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/src/explain.py#L152).

## How Ranking Works

Each row in the recommendation table represents one `NTA x grade_level`.

Components are scored on a `0-100` scale:

- `affordability_score`
- `quality_score`
- `class_size_score`
- `school_density_score`
- `commute_score`
- `ell_support_score`
- `special_ed_support_score`
- `charter_access_score`

Base weights:

- affordability `0.28`
- quality `0.22`
- class size `0.12`
- school density `0.12`
- commute `0.10`
- ELL support `0.07`
- special education support `0.07`
- charter access `0.02`

Preference multipliers:

- prioritize school quality: `quality x 1.5`
- prioritize small class size: `class_size x 1.5`
- needs ELL support: `ell_support x 2.0`
- needs special education support: `special_ed_support x 2.0`
- wants charter options: `charter_access x 3.0`
- does not want charter options: `charter_access x 0.25`

## How RAG Works Now

The current local RAG flow is:

1. ingest official policy pages into [policy_documents.jsonl](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/data/policy_corpus/policy_documents.jsonl)
2. chunk them into [policy_chunks.jsonl](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/data/policy_corpus/policy_chunks.jsonl)
3. embed the chunks with local `all-MiniLM-L6-v2`
4. store vectors in Chroma under a provider-specific collection
5. build a policy query from the selected area, district, grade, preferences, reasons, and tradeoffs
6. retrieve the most relevant policy chunks
7. send only those retrieved chunks plus structured recommendation facts to the explanation model
8. validate returned citations against the retrieved chunk ids

The current default local stack is:

- embeddings: local `all-MiniLM-L6-v2`
- generation: local `gemma3:4b` via Ollama
- fallback: deterministic notes if the local model is unavailable

## Runtime Modes

### Default Local Mode

Configured in [.env](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/.env#L1):

- `EMBEDDING_PROVIDER=local`
- `REASONING_PROVIDER=ollama`
- `ENABLE_OPENAI=false`

This gives you:

- semantic retrieval with no API spend
- generated policy notes with no API spend
- a fully local RAG path

### Recommended Streamlit Deployment Mode

For a portfolio deployment on Streamlit Community Cloud, use:

- `EMBEDDING_PROVIDER=none`
- `REASONING_PROVIDER=deterministic`
- `ALLOW_PIPELINE_ON_STARTUP=false`

Why:

- Streamlit Community Cloud can deploy directly from GitHub and copy all repository files into the runtime environment: [file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)
- secrets and runtime settings should be passed through Streamlit's secrets management, not committed in the repo: [secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- hosted portfolio deployments should rely on committed prebuilt artifacts, not rebuild the full pipeline at app startup

### Deterministic Mode

If Ollama is not running, the app still works.

You still get:

- deterministic ranking
- retrieval fallback
- deterministic policy notes

### Optional OpenAI Mode

Supported, but not required.

You would enable it only if you want hosted generation quality and are willing to pay for it.

## Evaluator Checklist

Use this to assess whether the system is doing the right thing:

- ranking appears before any explanation step
- changing user preferences changes the structured ranking
- clicking `Add grounded policy notes` adds citations but does not reorder results
- `Sources and retrieved context` shows the grounding text used for the explanation
- `Compare selected areas` explains tradeoffs but does not recompute scores
- app status panel reports freshness and retrieval mode
- outputs are reproducible from `python -m src.pipeline`

## Assessment Notes

### Strengths

- clear separation between ranking and explanation
- real public data only
- local-first RAG path
- citations visible in the UI
- explicit guardrails around uncertainty and admissions
- strong portfolio story because the AI boundary is auditable

### Current Limitations

- `K-5` in NYC can depend on exact address and zoning details, which this MVP does not model
- affordability remains a rent proxy, not live market inventory
- some support indicators are broad public-data signals rather than school-by-school guarantees
- local generation is slower than deterministic mode
- upstream NYC source schemas can still drift over time

## Project Structure

```text
nyc_school_access_decision_assistant/
├── README.md
├── requirements.txt
├── .env.example
├── .env
├── data/
│   ├── raw/
│   ├── processed/
│   └── policy_corpus/
├── notebooks/
│   └── exploration.ipynb
├── outputs/
│   ├── evaluations/
│   ├── figures/
│   └── tables/
├── scripts/
│   └── start_ollama_local.sh
├── src/
│   ├── app.py
│   ├── chunking.py
│   ├── config.py
│   ├── embeddings.py
│   ├── explain.py
│   ├── ingest_policy.py
│   ├── ingest_structured.py
│   ├── pipeline.py
│   ├── recommend.py
│   ├── retrieve.py
│   ├── scoring.py
│   ├── utils.py
│   └── vector_store.py
└── tests/
    ├── test_embeddings.py
    ├── test_explain.py
    ├── test_retrieval.py
    ├── test_schema.py
    └── test_scoring.py
```

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
cp .env.example .env
```

If you want the fully local generation path:

```bash
./scripts/start_ollama_local.sh
```

Then in another terminal:

```bash
python -m src.pipeline
streamlit run src/app.py
```

For a hosted Streamlit deployment, `requirements.txt` is intentionally slimmer than `requirements-local.txt`. The hosted app only needs the runtime stack, while the full local pipeline needs the heavier geospatial and workbook-processing dependencies.

## GitHub And Streamlit Deployment

### 1. Prepare The Repository

- commit the prebuilt deployment artifacts tracked by [.gitignore](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/.gitignore)
- do not commit `.env`
- keep `.cache/` untracked
- use [streamlit_app.py](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/streamlit_app.py) as the hosted entrypoint

### 2. Push To GitHub

Initialize a repository locally if needed, add the files, commit, and push to GitHub.

### 3. Deploy On Streamlit Community Cloud

Use the official flow:

1. connect your GitHub account: [connect GitHub](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account)
2. create a new app from your repository: [deploy your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
3. choose [streamlit_app.py](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/streamlit_app.py) as the entrypoint
4. paste hosted settings from [.streamlit/secrets.example.toml](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/.streamlit/secrets.example.toml) into the app's secrets dialog

This first hosted deployment should use deterministic mode, not Ollama.

## What The Pipeline Produces

Running [src/pipeline.py](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/src/pipeline.py#L220) will:

- cache raw official data into `data/raw/`
- build processed tables into `data/processed/`
- build and chunk the policy corpus into `data/policy_corpus/`
- build semantic retrieval artifacts into `data/processed/chroma/`
- write freshness and provenance metadata into [source_manifest.json](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/outputs/evaluations/source_manifest.json)
- write charts into `outputs/figures/`
- write sample recommendation output into [sample_recommendations.csv](/Users/paolorivas/Documents/Codex/Portafolio_A/NYC_school_access_decision_assistant/outputs/tables/sample_recommendations.csv)

## Tests

Run:

```bash
python -m unittest discover -s tests
```

Covered areas:

- schema expectations for core outputs
- scoring behavior and monotonicity
- retrieval fallback behavior
- explanation payload normalization
- local embedding provider behavior

## Suggested Next Improvements

- address-aware zoning or attendance-zone integration if an official source becomes practical
- finer-grained affordability geography
- stronger source-drift alerts and source contracts
- lighter or faster local explanation models
- richer mobile interaction between map and recommendation cards
- stronger end-to-end evaluation for retrieval quality and explanation faithfulness
