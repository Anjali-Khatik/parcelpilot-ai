# ParcelPilot Source Reliability Strategy

ParcelPilot uses retrieval-augmented generation, but the final answer is not based on vector similarity alone. Retrieval relevance answers "what text looks related to the question?" Source authority answers "which evidence is allowed to govern this answer?" Those are separate concepts in this implementation.

The system can retrieve a deprecated policy because it is textually similar to a question. That does not mean the deprecated policy should determine the answer. The reliability layer evaluates source authority, applicability, conflict state, and confidence before the agent composes a user-facing response.

## Why Vector Similarity Is Insufficient

Vector search is useful for finding candidate evidence, but it is not a policy engine. It can rank a source highly because the wording matches the question, even when:

- the source is deprecated
- the source belongs to a different customer
- a customer agreement overrides a general policy
- a historical ticket contains incorrect past guidance
- two current authoritative sources disagree
- the result is relevant to the topic but not applicable to the specific account, order, or clause

For that reason, Chroma retrieval and reranking are only the first step. Authority and conflict handling are evaluated later by deterministic modules under `app/reliability/`.

## Source Authority Table

| Source type | Example metadata | Authority behavior | Implementation |
| --- | --- | --- | --- |
| Applicable customer agreement | `document_type=customer_agreement`, matching `account_id` or customer | Highest authority when it applies to the customer and subject | `source_priority.py` |
| Current policy | `document_type=policy`, `status=current` | Governs general support rules unless overridden by an applicable customer agreement | `source_priority.py` |
| Current SOP | `document_type=sop`, `status=current` | Governs operational process and support handling steps | `source_priority.py` |
| Current product documentation | `document_type=product_documentation`, `status=current` | Authoritative for product behavior and known issues, but does not automatically override contracts | `source_priority.py` |
| Deprecated policy or SOP | `status=deprecated` | Useful for identifying conflicts, but should not normally determine the answer | `source_priority.py`, `conflict_resolver.py` |
| Historical ticket resolution | `document_type=historical_ticket` or similar context-only type | Context only; cannot override authoritative documents | `source_priority.py`, `conflict_resolver.py` |
| Unknown source | missing or unknown metadata | Low confidence; should not be used as sole support for a firm answer | `confidence.py` |

## Customer-Specific Agreement Applicability

Customer agreements can override general policies only when the agreement is applicable. Applicability is evaluated using metadata and request context:

- `account_id`
- `customer_name`
- `document_type`
- subject terms from the query
- source text where available

For example, the Northstar agreement can support an answer for Northstar only if the source metadata matches the Northstar account context. It must not be used to answer a LumenWorks customer question. Customer-mode retrieval also enforces account isolation before evidence is returned.

Implementation details:

- `app/tools/document_search.py` applies customer/account filters before returning evidence.
- `app/reliability/source_priority.py` assigns customer agreements the highest authority only when applicable.
- `app/data/access_control.py` handles structured-data record isolation separately.

## Current vs Deprecated Policy

Current policies and SOPs are preferred over deprecated versions. Deprecated documents are still useful because they can explain why the source base contains contradictory guidance. They are not silently discarded, but they are marked as deprecated and normally cannot determine the final answer.

Implementation details:

- `document_search.py` excludes deprecated sources by default.
- Deprecated sources can be intentionally retrieved with `include_deprecated=True` for conflict analysis.
- `source_priority.py` assigns deprecated sources to the `DEPRECATED_REFERENCE` authority band.
- `conflict_resolver.py` reports deprecated conflicts explicitly.

## SOP Authority

SOPs are authoritative for support and operations workflow. For example, a cancellation or service-credit SOP can govern process steps, required checks, and follow-up workflow. SOPs do not automatically override a customer-specific contractual entitlement.

In the authority model, current SOPs share the `CURRENT_POLICY_OR_SOP` priority band with current policies. If an applicable customer agreement conflicts with a general SOP, the customer agreement has higher authority for customer-specific contractual terms.

## Product Documentation Authority

Product documentation is authoritative for product behavior and known issues. It is useful for questions such as:

- expected product behavior
- known issue status
- operational limitations
- product-specific troubleshooting context

Product documentation should not automatically override contractual terms or support entitlements. If product documentation and a customer agreement appear to conflict, the system should surface the conflict or rely on the agreement when the agreement clearly applies to the customer and subject.

## Historical Tickets Are Context Only

Historical ticket resolutions can be useful context, but they may contain outdated or incorrect guidance. They cannot override policies, SOPs, product documentation, or customer agreements.

The reliability layer treats historical tickets and similar internal notes as context-only sources. If a historical resolution conflicts with a current authoritative source, the conflict is recorded, but the historical ticket does not govern the answer.

## Conflict Detection

Conflict detection happens after retrieval and authority assessment. The system does not simply choose the highest vector-similarity chunk and ignore the rest.

`app/reliability/conflict_resolver.py` organizes evidence into:

- authoritative sources
- supporting sources
- conflicting sources
- deprecated sources
- context-only sources

It can detect deterministic conflicts for supported claim patterns, including examples such as cancellation fee guidance, failed-pickup credit thresholds, and bulk-upload row limits. It also honors explicit claim metadata when present.

## Unresolved Conflict Behavior

If two equally authoritative applicable sources materially disagree, the system marks the conflict as unresolved. It should not invent a winner.

Expected behavior:

- surface the conflict
- cite the conflicting sources
- avoid a firm unsupported answer
- recommend escalation or human review

If a lower-authority source conflicts with a higher-authority source, the lower-authority source is organized as conflicting or overridden, not silently discarded.

## Confidence and Escalation Behavior

`app/reliability/confidence.py` decides whether there is enough reliable evidence to answer directly. It uses deterministic signals, not the LLM's self-reported confidence.

Signals include:

- whether required structured records were found
- whether authoritative applicable sources were retrieved
- whether unresolved conflicts exist
- retrieval quality scores
- missing structured fields
- whether a requested exception is supported
- whether the request requires human judgment

If confidence is low, required evidence is missing, or a conflict is unresolved, the graph routes toward escalation or human review rather than hallucinating an answer.

## Source Citations

User-visible citations are built by `app/reliability/citation.py`. Citations are designed to show concise evidence without exposing sensitive data.

Document citations may include:

- document name
- page number when available
- section or clause when available
- source status such as current or deprecated

Structured-data citations may include:

- record type
- record identifier
- status when relevant

The citation layer does not invent page numbers, clauses, or record IDs. It formats only metadata that has already been returned by authorized retrieval or structured-data tools.

## Deterministic Code vs LLM Responsibilities

Deterministic code handles:

- account and record authorization
- document metadata normalization
- retrieval filters
- structured-data lookups
- source authority ranking
- customer-agreement applicability checks
- current/deprecated handling
- conflict organization
- confidence routing
- calculations
- state-changing action confirmation checks
- citation construction

The LLM may handle:

- intent classification when available
- concise natural-language answer composition
- summarizing evidence already supplied by tools
- explaining proactive alerts from structured metrics
- asking clarification questions

The LLM must not handle:

- authorization
- customer data isolation
- confirmation state
- raw SQL generation
- policy authority decisions
- arithmetic or SLA math
- unsupported exception approval
- hidden chain-of-thought disclosure

In short: retrieval finds candidates, deterministic reliability code decides what evidence can be trusted, and the LLM explains the result using only authorized tool evidence and citations.
