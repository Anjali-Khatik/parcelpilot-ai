# Product Note

## 1. Product Choice

ParcelPilot AI Support Copilot is implemented as one chatbot application with two operating contexts:

- Customer mode, where a customer can ask about their own account, orders, tickets, policies, and applicable agreements.
- Internal support/operations mode, where authorized ParcelPilot users can investigate customer issues, inspect scoped operational data, prepare state-changing actions, and review proactive alerts.

This product shape keeps the experience simple while sharing the same security, retrieval, reliability, and tool architecture across both audiences. The important distinction is not a separate bot; it is the trusted `UserContext`, role permissions, record-level access control, and UI mode that determine what each user can safely do.

For customers, the value is faster self-service without exposing another customer's data. For internal teams, the value is a grounded investigation assistant that can combine documents, structured data, calculations, and safe action preparation without relying on memory or unsupported model guesses.

## 2. Additional Client Problem Selected

The selected bonus problem is Proactive Issue Detection.

ParcelPilot support should not only react after a customer complains. In logistics, late pickups, missed SLA windows, recurring issue categories, and similar complaints across customers can become expensive quickly. A proactive signal gives support and operations teams a chance to intervene before a ticket becomes a breach, churn risk, or broader incident.

This matters because the same structured data used for support investigation can also surface operational risk. The implementation uses deterministic calculations rather than asking an LLM to infer trends from raw records.

## 3. Bonus Implementation

The proactive detection module currently detects:

- High-severity tickets approaching SLA.
- Tickets that have exceeded SLA.
- Recurring issue categories.
- Similar issues affecting multiple customers.
- Complaint or issue increases using a transparent heuristic when the dataset is too small for robust statistics.
- Other operational patterns that are supportable from the available structured data.

Alerts include supporting metrics, affected accounts, affected ticket IDs, and the workbook snapshot/reference time used for the calculation. The LLM can later summarize these alerts, but it is not responsible for the counts, thresholds, or SLA math.

## 4. What I Would Build Next

1. Production identity provider integration.
   Replace mocked demo authentication with SSO/OIDC, real user identity, account membership, and auditable session context.

2. Richer scoped authorization.
   Extend account scoping to include teams, regions, customer success ownership, temporary break-glass access, and policy-based authorization checks.

3. Production ticket-system and operations integrations.
   Connect prepared actions to real systems such as Zendesk, Jira, Salesforce, or internal operations tooling, while preserving the prepare -> confirm -> execute safety model.

4. Retrieval and evaluation observability.
   Track retrieved chunks, reranker scores, citations, conflict decisions, tool calls, latency, and evaluation outcomes so failures can be debugged instead of guessed at.

5. Human feedback loop.
   Allow support agents to mark answers as helpful, incorrect, incomplete, or escalated, and use that feedback to improve retrieval, documentation, and evaluation cases.

6. Calibrated confidence and escalation policy.
   Move from deterministic confidence levels to measured calibration based on historical outcomes, while keeping unresolved conflicts and missing evidence as hard escalation triggers.

7. Proactive alert feedback, deduplication, and monitoring.
   Add alert lifecycle management so teams can acknowledge, suppress, merge, or resolve alerts, and measure false positives and missed incidents.

## 5. Intentionally Left Out

This is a take-home implementation, not a production deployment. The project intentionally uses local data, mocked users, local vector storage, local DuckDB persistence, and a Streamlit interface.

The following were intentionally left out or kept lightweight:

- Real production authentication and identity lifecycle management.
- Live integrations with production order, ticket, CRM, or warehouse systems.
- Production-grade alert deduplication and incident management.
- Full audit/compliance reporting.
- Human approval queues beyond the local confirmation flow.
- Calibrated statistical confidence based on real historical outcomes.
- Large-scale monitoring, tracing, and cloud deployment automation.
- Legal-grade contract interpretation beyond deterministic source-priority and conflict handling.

The take-home scope focuses on the core AI engineering risks: authorization in the data layer, grounded retrieval, source reliability, deterministic calculations, safe state-changing actions, and clear escalation when evidence is insufficient.

## 6. Primary Product Metric

Primary metric: percentage of eligible support requests resolved correctly without human rework.

Definition:

`resolved correctly without human rework = eligible conversations where the copilot answer or prepared action is accepted, and the issue is not reopened, corrected, or manually reworked within a defined review window`

This is the best primary metric for ParcelPilot because it balances automation with quality. A high answer rate alone would reward overconfident automation; this metric rewards correct, grounded resolution.

Useful guardrail metrics:

- Unauthorized data exposure rate, with a target of zero.
- State-changing action executed without trusted confirmation, with a target of zero.
- Escalation rate for low-confidence or unresolved-conflict cases.
- Citation coverage for factual answers.
- Proactive alert precision and false-positive rate.
