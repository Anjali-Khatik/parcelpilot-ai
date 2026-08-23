# ParcelPilot AI Support Copilot Architecture

This document describes the implementation that currently exists in this repository. It does not describe planned features beyond the checked-in modules.

## 1. System Overview

ParcelPilot is a single Streamlit chatbot application backed by LangGraph, local document retrieval, DuckDB structured data, deterministic reliability checks, and mocked action persistence.

The app uses:

- Streamlit UI: `app/main.py`
- LangGraph workflow: `app/agent/graph.py`
- Mocked authentication: `app/security/authentication.py`
- Document retrieval: `app/retrieval/` and `app/tools/document_search.py`
- Structured data access: `app/data/` and `app/tools/data_query.py`
- Reliability checks: `app/reliability/`
- State-changing actions: `app/actions/` and `app/tools/action_tools.py`
- Groq LLM client: `app/llm/groq_client.py`

The LLM is optional at runtime. If Groq is unavailable, the graph has deterministic fallback behavior for intent classification and final response composition.

```mermaid
flowchart TD
    UI[Streamlit app/main.py] --> Auth[Mocked authentication]
    UI --> Graph[LangGraph agent]
    Graph --> DocTool[Document search tool]
    Graph --> DataTool[Structured data tool]
    Graph --> CalcTool[Calculation tool]
    Graph --> ActionTool[Action tools]
    Graph --> Proactive[Proactive detection]
    DocTool --> Chroma[(ChromaDB)]
    DataTool --> Access[Record access control]
    Access --> DuckDB[(DuckDB)]
    Graph --> Reliability[Source reliability, conflicts, confidence]
    Reliability --> Answer[Grounded answer with citations]
    ActionTool --> Confirm[Trusted UI confirmation]
    Confirm --> ActionDB[(Mocked action persistence)]
```

## 2. Combined Chatbot Design

The application exposes one chat interface with two operating contexts.

### Customer Mode

Customer mode is selected by choosing a customer demo user in the sidebar. Customer users have an `account_id` and an authorization scope containing only that account.

Customer users can ask about their own:

- account
- orders
- tickets
- applicable customer agreement
- policies/SOPs relevant to their request

The UI does not allow customers to impersonate another account. Data-layer authorization still enforces this even if the model or user text mentions another account.

### Internal Support/Operations Mode

Internal users are also selected through mocked demo login. Internal contexts have explicit `authorized_account_ids`.

Internal users can:

- investigate authorized account/order/ticket records
- retrieve documents and customer agreements in authorized scope
- prepare support actions
- view proactive alerts when their permissions include `VIEW_PROACTIVE_ALERTS`

The current demo users are defined in `app/security/authentication.py`.

## 3. LangGraph Agent Design

The LangGraph workflow is implemented in `app/agent/graph.py`. Shared state is defined in `app/agent/state.py`, and deterministic routing helpers live in `app/agent/router.py`.

The conceptual flow is:

```mermaid
flowchart TD
    Start([Start]) --> Understand[understand_request]
    Understand --> Route{Route by intent/tools}
    Route --> Docs[document_retrieval]
    Route --> Data[structured_data]
    Route --> Calc[calculation]
    Route --> Action[prepare_action]
    Route --> Alerts[proactive_alerts]
    Docs --> Reliability[assess_confidence]
    Data --> Reliability
    Calc --> Reliability
    Alerts --> Reliability
    Reliability --> Confidence{Can answer?}
    Confidence -->|yes| Final[final_response]
    Confidence -->|no| Escalate[escalate_or_uncertain]
    Action --> Await[await_confirmation]
    Await --> Stop([Wait])
    Stop --> Confirmed{Trusted confirmation?}
    Confirmed -->|yes| Execute[execute_action]
    Confirmed -->|no| Await
    Execute --> Final
```

The graph does not run every tool for every request. Routing is based on validated intent/tool enums and deterministic state, not arbitrary free-form node names.

## 4. Tool Architecture

### Document Retrieval

`app/tools/document_search.py` is the agent-facing document tool. It:

- embeds the query with `app/retrieval/embeddings.py`
- searches Chroma via `app/retrieval/vector_store.py`
- applies metadata/account filters
- reranks results via `app/retrieval/reranker.py`
- annotates evidence with authority using `app/reliability/source_priority.py`
- returns evidence items, not final answers

### Structured Data

`app/tools/data_query.py` exposes safe domain methods:

- `lookup_account`
- `lookup_order`
- `lookup_ticket`
- `list_account_orders`
- `list_account_tickets`
- `search_orders_by_status`
- `search_tickets_by_status`

It does not accept arbitrary SQL. Authorization is checked before protected data is returned.

### Calculations

`app/tools/calculations.py` performs deterministic arithmetic and time calculations, including:

- pickup delay
- delivery delay
- elapsed time
- SLA status
- service-credit amount when explicit inputs are supplied
- counts and percentages

Dataset time-based calculations can use the workbook snapshot/reference time from the database layer.

### Actions

`app/tools/action_tools.py` wraps:

- escalation
- ticket update
- follow-up creation

The wrappers separate preparation from execution. Execution requires trusted confirmation state from the UI/application, not a model-supplied `confirmed=True` argument.

### Proactive Detection

`app/tools/proactive_detection.py` implements deterministic internal-only alerts for authorized users. It scans structured orders and tickets for:

- high-severity tickets approaching SLA
- SLA breaches
- recurring issue categories
- issue spikes using transparent heuristics when history is small
- similar issues across multiple customers
- operational patterns supported by order data

## 5. Document Pipeline

The document pipeline is implemented as local preprocessing plus runtime retrieval.

```mermaid
flowchart LR
    PDF[PDF files] --> Normalize[retrieval/ingest.py]
    Normalize --> Chunk[retrieval/chunking.py]
    Chunk --> Embed[retrieval/embeddings.py]
    Embed --> Chroma[retrieval/vector_store.py]
    Chroma --> Search[tools/document_search.py]
    Search --> Rerank[retrieval/reranker.py]
    Rerank --> Authority[reliability/source_priority.py]
    Authority --> Evidence[Evidence items]
```

The ingestion script is `scripts/ingest_documents.py`.

Current document metadata includes fields such as:

- document name
- source path
- document type
- status
- authority category
- page number
- account/customer metadata when applicable

## 6. Structured-Data Pipeline

Structured workbook data is loaded locally into DuckDB.

```mermaid
flowchart LR
    Excel[ParcelPilot_Assessment_Data.xlsx] --> Loader[data/loader.py]
    Loader --> Dataset[ParcelPilotDataset]
    Dataset --> DuckDB[data/database.py]
    DuckDB --> DomainQueries[Safe domain methods]
    DomainQueries --> AccessControl[data/access_control.py]
    AccessControl --> ToolResults[tools/data_query.py]
```

The database initialization script is `scripts/initialize_database.py`.

The loader:

- reads all workbook sheets
- normalizes sheet and column names
- extracts dataset snapshot/reference time from the workbook `readme` sheet
- validates required sheets and basic integrity
- parses obvious datetime columns

The DuckDB layer exposes domain-specific methods such as `get_order`, `get_ticket`, and `find_orders`. It does not expose raw SQL execution to the agent.

## 7. Security

### Mocked Authentication

Authentication is intentionally mocked for the assessment. Demo users are defined in `app/security/authentication.py`.

`UserContext` contains:

- user ID
- display name
- role
- account ID for customers
- authorized account IDs
- permissions derived from role

Permissions are not derived from user text or LLM output.

### Roles and Permissions

Roles are defined in `app/security/roles.py`:

- `CUSTOMER`
- `SUPPORT_AGENT`
- `OPERATIONS_AGENT`
- `ADMIN`

Permissions and role mappings are defined in `app/security/permissions.py`.

### Tool/Data-Layer Access Control

Record-level authorization is implemented in `app/data/access_control.py`.

The important boundary is that authorization happens before protected account, order, or ticket data is returned. Customer users can access only their own account scope. Internal users must have the right permission and must be scoped to the target account.

## 8. Trust and Reliability

Reliability logic is deterministic and separate from vector similarity.

Implemented reliability modules:

- `source_priority.py`: source authority and applicability
- `conflict_resolver.py`: conflict organization
- `confidence.py`: can-answer/escalation decision support
- `citation.py`: user-visible source references

Authority rules currently implemented:

- Applicable customer agreements have highest authority.
- Current policies and SOPs govern general support/process rules.
- Product documentation is authoritative for product behavior and known issues.
- Deprecated documents can identify conflicts but should not normally determine the answer.
- Historical/context-only sources cannot override authoritative documents.

If two equally authoritative applicable sources conflict, the system marks the conflict unresolved and should recommend escalation or human review rather than inventing a winner.

See `docs/source_reliability.md` for more detail.

## 9. Action Safety

State-changing operations use a two-phase pattern:

```mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit UI
    participant Graph
    participant Tool as Action Tool
    participant Store as Mock persistence

    User->>Graph: Request action
    Graph->>Tool: prepare_*
    Tool-->>Graph: Draft + confirmation required
    Graph-->>UI: Show proposed action
    UI-->>User: Confirm / Cancel buttons
    User->>UI: Confirm
    UI->>Graph: TrustedConfirmationState
    Graph->>Tool: execute_* with trusted confirmation
    Tool->>Store: Persist mocked action
    Tool-->>Graph: Execution result
```

The model cannot execute an action just by producing text such as "yes" or an argument like `confirmed=True`. Only the UI creates `TrustedConfirmationState`.

Implemented actions:

- escalation: `app/actions/escalation.py`
- ticket update with audit entries: `app/actions/ticket_update.py`
- follow-up task creation: `app/actions/followup.py`

## 10. Proactive Issue Detection

Proactive detection is implemented in `app/tools/proactive_detection.py` and exposed in the Streamlit UI for authorized internal users.

It uses structured ticket/order data and the dataset snapshot/reference time. It does not use the LLM for counts, SLA math, or threshold evaluation.

Alerts include:

- alert ID
- alert type
- severity
- affected accounts
- affected ticket IDs
- supporting metrics
- detected-at reference time
- explanation data

## 11. Technical Trade-Offs

Current trade-offs:

- Authentication is mocked rather than integrated with a real identity provider.
- Action persistence is mocked locally through DuckDB tables.
- Retrieval quality depends on local document ingestion and Chroma persistence being run first.
- Some conflict detection uses deterministic claim patterns and explicit metadata; it does not attempt full legal interpretation.
- The LLM can compose responses, but core safety decisions are deterministic.
- The app supports deterministic fallback behavior when Groq is missing, but richer natural-language behavior requires `GROQ_API_KEY`.
- The system is optimized for assessment clarity and testability, not production scale.

## 12. Deployment Architecture

The current deployment target is local execution.

Setup flow:

```mermaid
flowchart TD
    DataPack[Assessment data pack] --> Docs[data/documents]
    DataPack --> Workbook[data/ParcelPilot_Assessment_Data.xlsx]
    Docs --> Ingest[scripts/ingest_documents.py]
    Ingest --> VectorDB[data/vector_db]
    Workbook --> InitDB[scripts/initialize_database.py]
    InitDB --> DuckDB[data/parcelpilot.duckdb]
    Env[.env / environment variables] --> App[streamlit run app/main.py]
    VectorDB --> App
    DuckDB --> App
```

Relevant environment variables are shown in `.env.example`, including:

- `GROQ_API_KEY`
- `GROQ_MODEL`
- `EMBEDDING_MODEL`
- `CHROMA_PERSIST_DIR`
- `PARCELPILOT_EXCEL_PATH`
- `PARCELPILOT_DOCUMENT_DIR`
- `DUCKDB_PATH`

No cloud deployment, container image, or managed hosting configuration is currently implemented.
