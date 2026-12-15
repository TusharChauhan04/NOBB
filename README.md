# NeuralOrbit Brain — Python Foundation

**Version:** 0.1.0  
**Purpose:** A separate Python package for the NeuralOrbit Brain workstream.  
**Integration:** Designed to plug into the existing NeuralOrbit FastAPI backend.  
**Status:** Initial implementation foundation. It is not connected to the live NeuralOrbit backend or production data.

## What is included

1. **Central Brain engine** — loads the company context, policies, sources and verified outcome history. It asks a self-hosted model for a structured answer.
2. **Self-hosted AI client** — calls OpenAI-compatible private endpoints. It has no cloud-model fallback.
3. **RAG** — splits text, creates local embeddings and stores tenant-scoped chunks in Postgres/pgvector. It returns source citations.
4. **Private Business Brains** — one logical configuration and data boundary per tenant/workspace. The package does not create one VM or model per customer.
5. **Specialist agents** — CRM, Marketing, Website, Shield and General agent roles. They analyze and propose. They do not execute actions by themselves.
6. **Action gateway** — checks a registered action, validates its arguments, requires approval and checks execution permission. Execution is disabled by default.
7. **Reward and learning adapter** — sends feedback to an adapter for the existing NeuralOrbit Reward Engine. It only makes verified outcomes available to the learning context.
8. **FastAPI router** — exposes routes that use the existing backend's authenticated tenant context.
9. **Postgres repository and additive SQL migration** — an optional implementation of the storage contract.

## Important design choices

- **Python** is used for the Brain, RAG, agents, learning and API module.
- **Hugging Face Hub** is the model source and discovery point. It is not the serving runtime.
- **Llama** remains a model candidate. This package does not lock a model version or license.
- **vLLM** is the production serving candidate. Configure its private OpenAI-compatible endpoint in `.env`.
- **Ollama** can be used for local experiments. It is not required by this package.
- **Supabase Postgres + pgvector** is the intended first storage path. Keep the current Supabase project. Review the live schema before applying the migration.
- **Cloudflare is not required** for this RAG design.
- No production prompt, customer record or embedding should be sent to a third-party model API.
- A Business Brain is a tenant-scoped logical environment. It is not a separate model server per customer.
- The 10/20/50/100 learning setting controls how many recent verified examples are added to the decision context. It does **not** train or change model weights.
- The Reward Engine in the existing backend remains the source of reward records. This package has an adapter slot. It does not create a competing Reward Engine.
- The package accepts extracted text for RAG. Company profile and goals form structured Business Brain context. Documents and approved business notes can be ingested as sources, including `source_type="memory"`. Verified outcome history is stored separately. Connect your existing document parser/OCR to this ingestion service after the OCR code has been reviewed.
- Action proposals are not actions that have run. No external CRM or advertising connector is included here.

## Project structure

```text
neuralorbit_brain_package/
├── src/neuralorbit_brain/
│   ├── actions/       # allow-listed actions, approval and execution gate
│   ├── agents/        # CRM, Marketing, Website, Shield, General
│   ├── api/           # FastAPI router for the existing backend
│   ├── db/            # repository contract and PostgreSQL/pgvector adapter
│   ├── learning/      # Reward Engine adapter and verified learning context
│   ├── llm/           # private, OpenAI-compatible model/embedding client
│   ├── rag/           # chunking, ingestion and retrieval
│   ├── brains.py      # tenant Business Brain provisioning
│   ├── engine.py      # central reasoning engine
│   ├── config.py
│   └── schemas.py
├── migrations/        # additive Brain tables and RLS policies
├── examples/          # backend connection examples
└── tests/             # unit tests
```

## 1. Install

Use Python 3.11 or newer.

```bash
cd neuralorbit_brain_package
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"

# Only when you use the supplied asyncpg/Postgres adapter:
# pip install -e ".[dev,postgres]"
```

Copy `.env.example` to `.env` and set the model, embedding and database values. Do not put secrets in source control.

## 2. Run the tests

```bash
pytest -q
```

The included unit tests use fakes. They do not connect to Supabase, Azure, Zoho, Salesforce, Meta or Google.

## 3. Model and embedding endpoint

Start a self-hosted model server separately. For example, configure vLLM to serve the selected open-weight model on a private address. Set:

```env
MODEL_BASE_URL=http://PRIVATE_MODEL_HOST:8000/v1
MODEL_NAME=YOUR_SELECTED_MODEL_ID
EMBEDDING_BASE_URL=http://PRIVATE_EMBEDDING_HOST:8001/v1
EMBEDDING_MODEL=YOUR_SELECTED_EMBEDDING_MODEL
EMBEDDING_DIMENSIONS=1024
```

The embedding model and its output dimensions must match. The default value `1024` is a configuration example, not a final model decision. Do not use a public endpoint for production business data.

## 4. Database setup

The package includes `PostgresBrainRepository`, which uses `asyncpg` and transaction-local `app.tenant_id` scope. It also applies explicit tenant filters to queries.

**Important:** The architecture handoff says to preserve the existing `database.q()` database access path. The factory accepts a custom `BrainRepository`. The preferred integration is to implement the contract in `db/protocols.py` using the existing `database.q()` abstraction, then call `build_brain_services(repository=your_repository, ...)`. Use the supplied asyncpg adapter only if the current backend review approves a direct pool. Do not create a second database access path without approval.

When you use the existing database layer, the setup will look like this after its adapter is implemented:

```python
repository = ExistingDatabaseQBrainRepository(database)  # implement BrainRepository
services = build_brain_services(repository=repository, reward_sink=reward_sink)
```

The SQL file is additive:

```text
migrations/001_neuralorbit_brain.sql
```

Do not run it against production until Part 1 is complete, the live schema is checked, the migration is reviewed, and a backup/rollback path exists. Check where the `vector` extension is installed in the current Supabase project. If it is not in the `extensions` schema, adjust the type reference before running the migration.

The database role used by the app must not bypass row-level security. The repository sets the tenant context inside each transaction. The repository also filters every query by tenant ID. The backend must pass the verified workspace ID, never a browser-supplied tenant ID.

The migration intentionally does not add an ANN vector index yet. The final embedding model and dimension are not selected. Add and benchmark the correct HNSW or IVFFlat index after the model is fixed.

## 5. Connect the router to the existing FastAPI app

The existing backend owns authentication. It must supply a dependency that returns `TenantContext` from trusted server-side state.

```python
from fastapi import FastAPI, Depends
from neuralorbit_brain.api import create_brain_router
from neuralorbit_brain.factory import build_brain_services, create_postgres_pool
from neuralorbit_brain.config import get_settings
from neuralorbit_brain.schemas import TenantContext

app = FastAPI()

# Replace this with the current NeuralOrbit auth + workspace dependency.
async def get_brain_tenant_context(/* existing auth dependencies */) -> TenantContext:
    # Resolve tenant/workspace from the verified user and server-side membership.
    # Do not read tenant_id from request JSON, query string or browser state.
    ...

@app.on_event("startup")
async def startup():
    pool = await create_postgres_pool(get_settings())
    app.state.brain_pool = pool
    app.state.brain_services = build_brain_services(pool)
    app.include_router(
        create_brain_router(app.state.brain_services, get_brain_tenant_context),
        prefix="/api/v1/brain",
    )

@app.on_event("shutdown")
async def shutdown():
    await app.state.brain_services.ai.close()
    await app.state.brain_pool.close()
```

This is a connection example. Adapt it to the project's actual lifespan pattern, dependency names and database layer. Do not copy it over the existing app without checking how startup and shutdown are already handled.

Required permissions in the supplied router:

- `brain:configure` — provision or update the workspace Brain.
- `brain:ingest` — add approved knowledge text.
- `brain:query` — ask the Brain questions.
- `brain:feedback` — submit user feedback.
- `brain:delete_knowledge` — delete a knowledge source and its derived chunks.
- `brain:verify_outcome` — mark an outcome as verified for learning. Only trusted roles/services should receive this.
- `brain:approve_actions` — approve action proposals.
- `brain:execute_actions` — execute approved actions after a real executor is connected.

Map these permission names to the existing NeuralOrbit role and permission model. Do not add a weaker parallel permission system.

## 6. Connect the existing Reward Engine

The package does not create reward totals or a second reward pipeline. Pass an adapter that calls the current backend Reward Engine.

```python
from neuralorbit_brain.learning import CallableRewardSink

async def send_feedback_to_existing_reward_engine(
    *, tenant_id, user_id, decision_id, verdict, reason,
    outcome_reference, outcome_verified,
):
    # Map these values to the real existing Reward Engine service.
    # Return its canonical reward/event reference.
    return await existing_reward_engine.record_brain_feedback(
        tenant_id=tenant_id,
        user_id=user_id,
        decision_id=decision_id,
        verdict=verdict,
        reason=reason,
        outcome_reference=outcome_reference,
        outcome_verified=outcome_verified,
    )

reward_sink = CallableRewardSink(send_feedback_to_existing_reward_engine)
services = build_brain_services(pool, reward_sink=reward_sink)
```

`record_brain_feedback` above is an example adapter call. Replace it with the actual method and fields in the current Reward Engine. Do not assume this method already exists. Keep the Reward Engine's existing canonical event/write path.

Feedback is not automatically a verified outcome. The API only passes `outcome_verified=True` when the trusted backend context has `brain:verify_outcome`.

## 7. Connect the OCR and document upload flow

The current package accepts extracted text at `RAGService.ingest_text()` or `POST /knowledge/text`.

Connect the existing OCR/document pipeline before calling ingestion:

```text
Upload -> file type/size checks -> malware scan -> text extraction/OCR
       -> RAGService.ingest_text() -> local embeddings -> pgvector
```

Do not mark a document ready until extraction and ingestion both succeed. Keep the original file reference, page numbers, source IDs and OCR confidence in source metadata when you extend the schema. OCR output is untrusted content and must never become a system instruction.

The OCR project has not been inspected in this package build. Reuse it only after a code review.

## 8. Connect safe actions later

The Brain can return proposed actions. It cannot invent an executable tool. The action must first be registered in `ActionRegistry` with:

- an exact action name;
- a module;
- a required permission;
- a strict argument schema;
- a maximum risk level.

Then connect a backend `ActionExecutor` to the current integration/action registry. Keep approval and execution checks in the backend. The default executor is disabled. Do not enable a live CRM, Meta or Google action until the audit/security gates pass and the connector has its own tests.

A proposal follows this path:

```text
Model proposal -> registered action check -> argument validation
               -> human approval -> backend permission check
               -> idempotent executor -> execution result -> verified outcome
```

## 9. API routes supplied

| Method | Route | Purpose |
|---|---|---|
| PUT | `/business-brain` | Create or update the current tenant's Brain config |
| GET | `/business-brain` | Read the current tenant's Brain config |
| POST | `/knowledge/text` | Ingest text already extracted and cleared by the backend |
| DELETE | `/knowledge/sources/{source_id}` | Delete a tenant-owned source and its chunks |
| POST | `/query` | Ask the Brain for an answer or recommendation |
| POST | `/feedback` | Record feedback and call the Reward Engine adapter |
| POST | `/actions/{action_id}/approve` | Approve a registered proposal |
| POST | `/actions/{action_id}/execute` | Execute only after an executor is connected and permissions pass |

The router is a module. The user-facing prefix is set by the existing backend when it includes the router.

## 10. Build verification in this package

The package was checked with Python syntax compilation and 9 local unit tests. The tests cover text chunking, learning-level rules, agent registration, action schema/risk checks, tenant-context shape and one structured Brain query using fakes. They do not prove production security or database correctness. No live Supabase database, live vLLM endpoint, OCR project, Reward Engine or customer connector was available for integration testing.

## 11. What is not included yet

This is an initial code foundation, not a finished production Brain. The following work still needs your integration/review:

- connect it to the actual NeuralOrbit backend, auth dependencies and `database.q()` layer;
- inspect current database tables and apply the additive migration only after review;
- inspect and connect the existing OCR project;
- choose and benchmark the exact Llama/open-weight model and embedding model;
- configure a private model-serving endpoint on Azure;
- map the actual Reward Engine method through the supplied callback;
- register and connect real tools and external platform connectors;
- add integration tests against a test database and the selected model;
- complete the security, tenant-isolation, performance, cost and deployment checks.

It does not connect Zoho, Salesforce, Meta Ads, Google Ads or live websites. Those remain in your integration workstream.
