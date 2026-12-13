# Pune Transit Pulse

Intelligent bus allocation and passenger demand prediction prototype.

**Prototype for a college mini-project; all records and locations are synthetic.** The fictional Pune-style routes and demand patterns are generated for demonstration only. They are not PMPML records, do not reproduce a JICA/CEPT/PKC survey, and do not establish or claim real-world accuracy. Do not use the recommendations for live dispatch.

The project separates its generated data source from feature/model/optimizer code. A future PMPML feed should replace the CSV/SQLite adapter while preserving the normalized stop-time, fleet, stop and route schemas. No live feed or real PMPML integration is included.

## Setup

Requires Python 3.11+ (requirements have been validated with Python 3.13 as well).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.cli gen-data
python -m src.cli train
python -m src.cli optimize
streamlit run src/dashboard/app.py
```

`gen-data` creates 60 days of 15-minute synthetic records in `data/raw/`, static reference CSVs, a fleet snapshot, and a SQLite database. It also creates the EDA plots and summary under `data/processed/`. `train` builds leakage-safe features, trains three regressors and a demand classifier, and writes metrics/model artifacts. `optimize` prints a dispatch recommendation and a same-held-out-period strategy comparison. Run `python -m src.cli --help` for options. Use `pytest` to run the test suite.

## Project layout

```text
data/raw/                 Generated synthetic CSVs and SQLite database
data/processed/           EDA, feature/model metrics and evaluation reports
docs/                     Data dictionary and dispatch policy
src/data_gen/             Reproducible synthetic data and SQLite adapter
src/features/             Chronological, lagged feature pipeline
src/models/               Forecast/classifier training and evaluation
src/optimizer/            OR-Tools CP-SAT dispatch assignment
src/dashboard/            Streamlit decision-support UI
src/agent/                Constrained local policy/data assistant
tests/                    Generator, features, model and optimizer checks
notebooks/                Reserved for optional exploration
```

## GenAI / agentic AI layer

The project includes a grounded, tool-using assistant in `src/agent/assistant.py`:

- **Tool routing:** detects operator intent and calls `get_stop_forecast`, `get_bus_status`, or `run_allocation_solver`.
- **RAG-style grounding:** retrieves relevant lines from `docs/data_dictionary.md` and `docs/dispatch_policy.md`.
- **Optional provider-backed GenAI:** with `OPENAI_API_KEY`, the assistant sends only the verified tool/document facts to an OpenAI-compatible chat endpoint for natural-language explanation.
- **Constraint safety:** the assistant cannot change CP-SAT constraints, invent missing records, or approve dispatch. The existing dashboard approval controls remain under dispatcher control.
- **Deterministic fallback:** if no API key or provider is configured, it returns verified local text instead of a generative answer.

For Streamlit Community Cloud, add these optional secrets in **App settings > Secrets**:

```toml
OPENAI_API_KEY = "replace-with-your-provider-key"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL = "gpt-4o-mini"
```

For a free-tier Gemini API key, use:

```toml
GEMINI_API_KEY = "replace-with-your-gemini-key"
OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
OPENAI_MODEL = "gemini-2.5-flash"
```

`OPENAI_BASE_URL` and `OPENAI_MODEL` are optional. `GEMINI_API_KEY` enables Gemini's OpenAI-compatible endpoint, while provider API quotas and availability are controlled by Google. The default remains local fallback when no key is configured. Do not store real credentials in source code or commit them to GitHub.

## Deploy on Streamlit Community Cloud

The generated synthetic data, SQLite database, trained model artifacts, and metrics are included in this repository so the app is ready to deploy without retraining.

1. Push this repository to GitHub.
2. Sign in to Streamlit Community Cloud with your GitHub account and choose **Create app**.
3. Select repository `DhavyaShah1/transit-pulse`, branch `main`, and main file path `src/dashboard/app.py`.
4. Open **Advanced settings** and select **Python 3.13** before deploying. The pinned dependencies, including OR-Tools 9.12, are compatible with Python 3.13; Python 3.14 does not have compatible wheels for this dependency set.
5. Deploy. The app reads its data and trained models from `data/raw/` and `data/processed/`.

If an existing Community Cloud app was created with Python 3.14, pushing code changes alone will not change its Python runtime. Streamlit requires deleting and redeploying the app to change Python versions. Note the existing custom subdomain (`transitpulsepune`) and GitHub coordinates, delete the app, then create it again with the same repository, branch, entrypoint, and custom subdomain, choosing Python 3.13 in **Advanced settings**.

No secrets or external API credentials are required. The dashboard prominently identifies all records and model results as synthetic.

## Architecture

```mermaid
flowchart LR
    A[Synthetic generator / future PMPML adapter] --> B[CSV + SQLite]
    B --> C[Leakage-safe features]
    C --> D[Forecast model + classifier]
    D --> E[OR-Tools CP-SAT optimizer]
    B --> F[Streamlit dashboard + operator chat]
    E --> F
    F --> H[Grounded GenAI assistant]
    H --> I[Data/policy retrieval + verified tools]
    I --> D
    I --> E
    F --> G[Dispatcher approve / reject / edit]
    G --> B
```

## Prototype limitations and replacement points

- `src/data_gen/generator.py` is the synthetic source. Replace its adapter boundary with validated, authorized PMPML observations and live fleet/GPS inputs; keep the schemas documented in `docs/data_dictionary.md`.
- Demand levels and weather/event effects are illustrative synthetic rules. The labels “low / medium / high” are generated from training-set tertiles, not operational thresholds.
- Forecasts are evaluated on a chronological held-out tail of this generated series. Scores describe only this synthetic comparison.
- Dispatch is a decision-support demonstration. Stale GPS and maintenance buses are excluded; candidate route, capacity and ETA constraints are enforced. The dispatcher remains responsible for any real-world decision.
- `src/agent/assistant.py` uses local retrieval and deterministic tools, not an LLM. It does not invent data and cannot modify solver constraints.

## Demo (3–5 minutes)

1. Run `python -m src.cli gen-data`; show the sample rows, fictional routes and `data/processed/eda/` plots.
2. Run `python -m src.cli train`; present `data/processed/model_metrics.json` and `evaluation_comparison.csv`. Emphasize that the held-out results are synthetic-only.
3. Run `python -m src.cli optimize`; explain a recommendation’s predicted load, seat capacity, route and ETA, then show an ineligible maintenance/stale bus being skipped.
4. Run `streamlit run src/dashboard/app.py`; select a route/stop, inspect the observed-versus-forecast chart, and approve, reject or edit a recommendation. Confirm the decision is saved in SQLite.
5. Close by describing how an authorized, quality-checked data adapter could replace the generator without changing the model or optimizer interfaces.
