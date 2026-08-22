# ParcelPilot AI Support Copilot

## Overview

ParcelPilot AI Support Copilot is a take-home AI Engineer assessment project for a fictional B2B logistics company.

The application implements one chatbot with two user contexts:

- Customer mode: customer users can ask about their own account, orders, tickets, policies, and applicable agreements.
- Internal support/operations mode: authorized ParcelPilot users can investigate scoped customer issues, use operational tools, and review proactive alerts.

The same underlying agent and tools are used in both modes. Access is controlled by mocked authentication, role permissions, and record-level authorization in the data/tool layer.

## Key Features

- Multi-step LangGraph agent workflow for routing between document retrieval, structured-data lookup, calculations, reliability checks, and actions.
- Document retrieval over supplied ParcelPilot PDFs using PyPDF, sentence-transformers, ChromaDB, metadata filters, and deterministic reranking.
- Excel to DuckDB structured-data pipeline for accounts, orders, tickets, and dataset snapshot/reference time.
- Source reliability and conflict handling that separates retrieval relevance from source authority.
- Customer-specific agreement handling, including account/customer applicability metadata.
- Record-level access control so customer users cannot retrieve another customer's data.
- Two-phase action safety for escalation, ticket updates, and follow-up creation.
- Explicit confirmation before any state-changing action executes.
- User-visible citations for document and structured-data evidence.
- Proactive Issue Detection for authorized internal users using deterministic/statistical checks over structured data.
- Streamlit UI with demo user selection, chat history, evidence display, tool activity, action confirmation controls, and proactive alert access.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit app] --> Auth[Mocked authentication]
    UI --> Graph[LangGraph agent]
    Graph --> DocTool[Document search tool]
    Graph --> DataTool[Structured data tool]
    Graph --> CalcTool[Calculation tool]
    Graph --> ActionTool[Action tools]
    Graph --> Reliability[Reliability checks]
    Graph --> Proactive[Proactive detection]

    DocTool --> Embed[Sentence-transformers]
    Embed --> Chroma[(ChromaDB)]
    DataTool --> Access[Record access control]
    Access --> DuckDB[(DuckDB)]
    ActionTool --> Confirm[Trusted UI confirmation]
    Confirm --> ActionStore[(Mock action persistence)]
    Reliability --> Answer[Grounded answer + citations]
```

More detail is available in [docs/architecture.md](docs/architecture.md).

## Tech Stack

- Python
- Streamlit
- LangGraph
- LangChain Core
- LangChain Groq
- Groq API
- sentence-transformers
- ChromaDB
- DuckDB
- Pandas
- PyPDF
- OpenPyXL
- Pydantic
- python-dotenv
- pytest
- Docker and Docker Compose for local/containerized execution

## Project Structure

```text
app/
  actions/              # Prepared/executed state-changing operations
  agent/                # LangGraph state, router, and graph nodes
  data/                 # Excel loader, DuckDB access, record authorization
  llm/                  # Groq client, prompts, LLM boundary schemas
  reliability/          # Source priority, conflict, confidence, citations
  retrieval/            # PDF ingestion, chunking, embeddings, Chroma, reranking
  security/             # Roles, permissions, mocked authentication
  tools/                # Agent-facing document/data/calculation/action tools
  main.py               # Streamlit application
data/
  documents/            # Supplied assessment PDFs go here
  ParcelPilot_Assessment_Data.xlsx
docs/
  architecture.md
  product_note.md
  source_reliability.md
scripts/
  ingest_documents.py
  initialize_database.py
  run_evaluation.py
tests/
  test_access_control.py
  test_actions.py
  test_agent.py
  test_proactive_detection.py
  test_retrieval.py
  test_tools.py
Dockerfile
docker-compose.yml
requirements.txt
```

## Data Setup

The supplied ParcelPilot assessment data pack is not redistributed by this repository if licensing or permissions are unclear.

Place the supplied files here:

```text
data/documents/
  01_Support_Policy_v3_CURRENT.pdf
  02_Support_Policy_v2_DEPRECATED.pdf
  03_Cancellation_and_Service_Credit_SOP_v4.pdf
  04_Product_Operations_Guide_and_Known_Issues.pdf
  05_Northstar_Logistics_Enterprise_Agreement.pdf
  06_LumenWorks_Service_Agreement.pdf

data/ParcelPilot_Assessment_Data.xlsx
```

The repository `.gitignore` and `.dockerignore` exclude the supplied PDFs, workbook, ChromaDB files, and DuckDB runtime files by default.

## Environment Variables

Copy `.env.example` to `.env` and fill in local values:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Important variables:

- `GROQ_API_KEY`: Groq API key for LLM-backed behavior. Do not commit this.
- `GROQ_MODEL`: defaults to `openai/gpt-oss-20b`.
- `EMBEDDING_MODEL`: sentence-transformers model. Defaults in code/Docker to `sentence-transformers/all-MiniLM-L6-v2` when unset.
- `CHROMA_PERSIST_DIR`: local ChromaDB persistence directory.
- `PARCELPILOT_EXCEL_PATH`: path to the supplied Excel workbook.
- `PARCELPILOT_DOCUMENT_DIR`: path to the supplied PDF documents.
- `DUCKDB_PATH`: local DuckDB file path.

The app handles missing configuration errors gracefully in the UI, but a normal demo should provide `GROQ_API_KEY` and the supplied data pack.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first document-ingestion run may download the configured sentence-transformers model.

## Document Ingestion

After placing the supplied PDFs in `data/documents/`, run:

```bash
python scripts/ingest_documents.py
```

This loads PDFs, normalizes metadata, chunks text, creates local embeddings, and persists vectors to ChromaDB. Deterministic chunk IDs make the script safe to rerun.

## Database Initialization

After placing the supplied workbook at `data/ParcelPilot_Assessment_Data.xlsx`, run:

```bash
python scripts/initialize_database.py
```

This loads the workbook, validates required sheets, extracts the dataset snapshot/reference time, and initializes local DuckDB tables.

## Running the App

Run locally with Streamlit:

```bash
streamlit run app/main.py
```

Then open the local Streamlit URL shown in the terminal.

Optional Docker Compose local run:

```bash
docker compose up --build
```

The Compose setup mounts local data paths and loads `.env`; it does not place secrets directly in `docker-compose.yml`.

## Running Tests

```bash
pytest
```

Tests are designed to avoid live Groq calls. They use mocks and synthetic data where appropriate.

## Running Evaluation

```bash
python scripts/run_evaluation.py
```

The evaluation script runs a small reproducible suite covering retrieval, current/deprecated source handling, customer-specific agreements, structured-data lookup, access control, action confirmation, conflict handling, and proactive detection where data supports it.

## User Modes

Customer mode:

- Uses a mocked customer demo user.
- Has one `account_id`.
- Can access only records and customer-agreement evidence scoped to that account.
- Cannot impersonate another account through UI text or model output.

Internal support/operations mode:

- Uses mocked internal demo users.
- Has explicit authorized account scope.
- Can investigate authorized account/order/ticket records.
- Can prepare actions based on permissions.
- Can view proactive alerts when authorized.

Demo users and scopes are defined in `app/security/authentication.py`.

## Source Reliability Strategy

The retrieval system intentionally separates relevance from authority.

Short version:

- Vector search finds candidate evidence.
- Reranking improves retrieval order.
- Source priority evaluates authority and applicability.
- Current policies/SOPs outrank deprecated versions.
- Applicable customer agreements may override general policy.
- Product documentation is authoritative for product behavior and known issues.
- Historical/context-only sources cannot override authoritative documents.
- Unresolved conflicts route toward escalation or human review instead of hallucinated certainty.

See [docs/source_reliability.md](docs/source_reliability.md) for the full strategy.

## Confirmation Before Actions

State-changing operations use a prepare -> confirm -> execute pattern.

Implemented action types:

- Escalation
- Ticket update
- Follow-up creation

Preparation validates the proposed action but does not mutate state. Execution requires trusted confirmation state from the Streamlit UI/application. A model-generated argument like `confirmed=True` is not sufficient to execute an action.

## Proactive Issue Detection

The bonus proactive detection tool is available to authorized internal users.

It deterministically detects:

- High-severity tickets approaching SLA.
- SLA breaches.
- Recurring issue categories.
- Similar issues affecting multiple customers.
- Complaint/issue increases using transparent heuristics when history is small.
- Operational patterns supported by the available order/ticket data.

Alerts include affected records, supporting metrics, and the dataset snapshot/reference time used for detection.

## Important Design Decisions / Trade-offs

- Authentication is mocked for the assessment, but authorization is still enforced in the tool/data layer.
- The LLM is not trusted for permissions, account scope, confirmation state, SQL, or arithmetic.
- The agent uses domain-specific tools instead of arbitrary SQL execution.
- Document authority is handled deterministically rather than by vector similarity alone.
- Actions are mocked locally through DuckDB persistence rather than sent to a production ticketing system.
- The implementation favors small focused modules and testability over production-scale infrastructure.
- The app can handle missing Groq configuration, but best natural-language behavior requires a valid Groq API key.

## Limitations

- No production identity provider integration.
- No live order-management, ticketing, CRM, or warehouse integration.
- No production deployment pipeline beyond Docker/Docker Compose artifacts.
- No calibrated confidence model based on historical production outcomes.
- No full alert lifecycle management such as deduplication, acknowledgment, suppression, or incident ownership.
- Conflict detection is deterministic and practical for the assessment, not full legal or contractual reasoning.
- The local vector index and DuckDB database must be initialized from the supplied data pack before a complete demo.

## AI Tool Usage

AI coding tools such as Codex were used for implementation assistance, debugging, tests, documentation drafting, and review. Architecture/requirements interpretation, product judgment, and final validation were controlled by the candidate.

## Demo

Hosted application link: TBD

Demo video link: TBD

## License

See [LICENSE](LICENSE) for repository licensing information.

Any project license applies to original source code in this repository only. It does not grant rights to redistribute the supplied ParcelPilot assessment PDFs, Excel workbook, or any other external assessment data pack unless those materials are separately licensed for redistribution.
