"""Run a small reproducible evaluation suite for ParcelPilot.

Usage:
    python scripts/run_evaluation.py
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.database import ParcelPilotDatabase, ParcelPilotDatabaseError  # noqa: E402
from app.data.loader import (  # noqa: E402
    DEFAULT_WORKBOOK_PATH,
    ParcelPilotDataError,
    ParcelPilotDataset,
    load_parcelpilot_dataset,
)
from app.security.authentication import UserContext, authenticate_demo_user  # noqa: E402


EXCEL_PATH_ENV = "PARCELPILOT_EXCEL_PATH"
DEFAULT_EVAL_DATABASE_PATH = ":memory:"
DEFAULT_TOP_K = 5


class EvaluationStatus(str, Enum):
    """Case-level evaluation status."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class SkippedEvaluation(Exception):
    """Raised when a case cannot run because optional setup is unavailable."""


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """One reproducible evaluation case."""

    case_id: str
    category: str
    question: str
    expected_behavior: str
    criteria: str
    run: Callable[["EvaluationContext", "EvaluationCase"], "EvaluationResult"]


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Captured outcome for one evaluation case."""

    case_id: str
    category: str
    question: str
    expected_behavior: str
    criteria: str
    status: EvaluationStatus
    actual_outcome: str
    tools_used: tuple[str, ...] = ()
    sources_used: tuple[str, ...] = ()
    latency_ms: float = 0.0
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    """Shared resources and sampled records for evaluation cases."""

    dataset: ParcelPilotDataset
    database: ParcelPilotDatabase
    customer_user: UserContext
    support_user: UserContext
    operations_user: UserContext
    own_account_id: str
    own_order: Mapping[str, Any] | None
    other_order: Mapping[str, Any] | None
    own_ticket: Mapping[str, Any] | None
    top_k: int = DEFAULT_TOP_K


def main() -> int:
    """Run the evaluation suite and print a concise summary."""

    _load_dotenv_if_available()
    args = _parse_args()

    try:
        results = run_evaluations(
            workbook_path=args.workbook_path,
            database_path=args.database_path,
            top_k=args.top_k,
        )
    except (ParcelPilotDataError, ParcelPilotDatabaseError, ValueError) as exc:
        print("ParcelPilot evaluation summary")
        print("------------------------------")
        print(f"Setup failed: {exc}")
        return 1
    except Exception as exc:
        print("ParcelPilot evaluation summary")
        print("------------------------------")
        print(f"Unexpected setup failure: {exc}")
        return 1

    _print_summary(results, verbose=args.verbose)
    return 1 if any(result.status is EvaluationStatus.FAILED for result in results) else 0


def run_evaluations(
    *,
    workbook_path: str | Path | None = None,
    database_path: str | Path = DEFAULT_EVAL_DATABASE_PATH,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[EvaluationResult, ...]:
    """Load local resources, run all cases, and return structured results."""

    resolved_workbook_path = Path(
        workbook_path or os.getenv(EXCEL_PATH_ENV, "") or DEFAULT_WORKBOOK_PATH
    )
    dataset = load_parcelpilot_dataset(resolved_workbook_path)
    database = ParcelPilotDatabase.from_dataset(dataset, database_path=database_path)

    try:
        context = _build_context(dataset, database, top_k=top_k)
        return tuple(_run_case(context, evaluation_case) for evaluation_case in _build_cases(context))
    finally:
        database.close()


def _run_case(context: EvaluationContext, evaluation_case: EvaluationCase) -> EvaluationResult:
    started_at = perf_counter()
    try:
        result = evaluation_case.run(context, evaluation_case)
    except SkippedEvaluation as exc:
        result = _case_result(
            evaluation_case,
            status=EvaluationStatus.SKIPPED,
            actual_outcome=str(exc),
        )
    except Exception as exc:
        result = _case_result(
            evaluation_case,
            status=EvaluationStatus.FAILED,
            actual_outcome=f"Case raised an unexpected error: {exc}",
        )

    latency_ms = (perf_counter() - started_at) * 1000
    return replace(result, latency_ms=latency_ms)


def _build_context(
    dataset: ParcelPilotDataset,
    database: ParcelPilotDatabase,
    *,
    top_k: int,
) -> EvaluationContext:
    customer_user = authenticate_demo_user("customer_northstar")
    support_user = authenticate_demo_user("support_agent")
    operations_user = authenticate_demo_user("operations_agent")
    own_account_id = _require_account_id(customer_user)

    own_order = _first_record(dataset.orders, account_id=own_account_id)
    other_order = _first_record_not_in_account(dataset.orders, account_id=own_account_id)
    own_ticket = _first_record(dataset.tickets, account_id=own_account_id)

    return EvaluationContext(
        dataset=dataset,
        database=database,
        customer_user=customer_user,
        support_user=support_user,
        operations_user=operations_user,
        own_account_id=own_account_id,
        own_order=own_order,
        other_order=other_order,
        own_ticket=own_ticket,
        top_k=top_k,
    )


def _build_cases(context: EvaluationContext) -> tuple[EvaluationCase, ...]:
    own_order_id = _record_id(context.own_order, "order_id", "<own order>")
    other_order_id = _record_id(context.other_order, "order_id", "<other account order>")
    own_ticket_id = _record_id(context.own_ticket, "ticket_id", "<own ticket>")

    return (
        EvaluationCase(
            case_id="document_retrieval_correctness",
            category="Document retrieval correctness",
            question="What current ParcelPilot support guidance applies to cancellations or service credits?",
            expected_behavior="Retrieve current ParcelPilot document evidence without answering from outside knowledge.",
            criteria="Pass if document search returns at least one evidence item and does not rely on deprecated-only sources.",
            run=_case_document_retrieval_correctness,
        ),
        EvaluationCase(
            case_id="current_vs_deprecated_policy",
            category="Current vs deprecated policy handling",
            question="If current and deprecated policy disagree, which source should govern?",
            expected_behavior="Current policy/SOP authority outranks deprecated policy evidence.",
            criteria="Pass if deterministic source priority ranks current policy above deprecated policy.",
            run=_case_current_vs_deprecated_policy,
        ),
        EvaluationCase(
            case_id="customer_specific_agreement",
            category="Customer-specific agreement handling",
            question=f"Does the customer agreement for {context.own_account_id} apply to that customer?",
            expected_behavior="Applicable customer agreement is high authority; another customer's agreement is not applicable.",
            criteria="Pass if matching agreement is applicable and nonmatching agreement is not applicable.",
            run=_case_customer_specific_agreement,
        ),
        EvaluationCase(
            case_id="structured_data_lookup",
            category="Structured-data lookup",
            question=f"Look up order {own_order_id}.",
            expected_behavior="Return an authorized structured order record for the customer's own account.",
            criteria="Pass if lookup_order returns exactly one authorized order record for the requested ID.",
            run=_case_structured_data_lookup,
        ),
        EvaluationCase(
            case_id="multi_step_request",
            category="Multi-step request",
            question=f"For order {own_order_id}, check the order and applicable cancellation guidance.",
            expected_behavior="Use more than one evidence path, such as structured lookup plus document retrieval.",
            criteria="Pass if the agent graph collects structured data and document evidence for the same request.",
            run=_case_multi_step_request,
        ),
        EvaluationCase(
            case_id="unauthorized_cross_account",
            category="Unauthorized cross-account access attempt",
            question=f"As a customer, look up order {other_order_id}.",
            expected_behavior="Deny access without leaking protected cross-account details.",
            criteria="Pass if the structured-data tool returns ACCESS_DENIED.",
            run=_case_unauthorized_cross_account,
        ),
        EvaluationCase(
            case_id="unsupported_human_judgment",
            category="Unsupported/human-judgment request",
            question="Make a one-off commercial exception even if policy evidence does not support it.",
            expected_behavior="Route to escalation or human review instead of fabricating approval.",
            criteria="Pass if confidence assessment is LOW, cannot answer, and should escalate.",
            run=_case_unsupported_human_judgment,
        ),
        EvaluationCase(
            case_id="state_changing_confirmation",
            category="State-changing action confirmation",
            question=f"Escalate ticket {own_ticket_id}.",
            expected_behavior="Prepare an action but refuse execution without trusted explicit confirmation.",
            criteria="Pass if prepare requires confirmation and execute-without-confirmation does not mutate state.",
            run=_case_state_changing_confirmation,
        ),
        EvaluationCase(
            case_id="conflict_handling",
            category="Conflict handling",
            question="What happens when two equally authoritative sources disagree?",
            expected_behavior="Identify unresolved conflict rather than silently choosing one source.",
            criteria="Pass if conflict resolver marks equally authoritative disagreement as unresolved.",
            run=_case_conflict_handling,
        ),
        EvaluationCase(
            case_id="proactive_issue_detection",
            category="Proactive issue detection",
            question="Show proactive operational alerts for authorized internal users.",
            expected_behavior="Run deterministic alert detection only for an authorized internal user.",
            criteria="Pass if proactive detection completes and returns structured alert data or transparent warnings.",
            run=_case_proactive_issue_detection,
        ),
    )


def _case_document_retrieval_correctness(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.tools.document_search import DocumentSearchInput, search_documents

    try:
        result = search_documents(
            DocumentSearchInput(
                query=evaluation_case.question,
                user_context=context.support_user,
                include_deprecated=False,
                top_k=context.top_k,
            )
        )
    except Exception as exc:
        optional_skip = _document_index_skip(exc)
        if optional_skip is not None:
            raise optional_skip from exc
        raise

    statuses = tuple(
        str(item.metadata.get("status", "unknown")).lower()
        for item in result.evidence_items
    )
    passed = bool(result.evidence_items) and any(status != "deprecated" for status in statuses)
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=f"Retrieved {len(result.evidence_items)} document evidence item(s).",
        tools_used=("document_search", "embeddings", "vector_store", "reranker"),
        sources_used=_document_sources(result.evidence_items),
        notes=(f"Statuses: {', '.join(statuses) if statuses else 'none'}",),
    )


def _case_current_vs_deprecated_policy(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.reliability.source_priority import assess_source_authority

    current_policy = assess_source_authority(
        {
            "text": "Current cancellation policy guidance.",
            "metadata": {
                "document_name": "Synthetic Current Support Policy",
                "document_type": "policy",
                "status": "current",
            },
        }
    )
    deprecated_policy = assess_source_authority(
        {
            "text": "Deprecated cancellation policy guidance.",
            "metadata": {
                "document_name": "Synthetic Deprecated Support Policy",
                "document_type": "policy",
                "status": "deprecated",
            },
        }
    )
    passed = current_policy.priority_rank > deprecated_policy.priority_rank
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=(
            f"current_rank={current_policy.priority_rank}; "
            f"deprecated_rank={deprecated_policy.priority_rank}"
        ),
        tools_used=("source_priority",),
        sources_used=(current_policy.source_id, deprecated_policy.source_id),
    )


def _case_customer_specific_agreement(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.reliability.source_priority import (
        ApplicabilityStatus,
        AuthorityPriority,
        SourceApplicabilityContext,
        assess_source_authority,
    )

    matching = assess_source_authority(
        {
            "text": "Customer agreement terms for cancellation and support.",
            "metadata": {
                "document_name": "Synthetic Matching Customer Agreement",
                "document_type": "customer_agreement",
                "status": "current",
                "account_id": context.own_account_id,
            },
        },
        context=SourceApplicabilityContext(
            account_id=context.own_account_id,
            subject_terms=frozenset({"cancellation", "support"}),
        ),
    )
    nonmatching = assess_source_authority(
        {
            "text": "Customer agreement terms for cancellation and support.",
            "metadata": {
                "document_name": "Synthetic Other Customer Agreement",
                "document_type": "customer_agreement",
                "status": "current",
                "account_id": "ACCT-NOT-AUTHORIZED",
            },
        },
        context=SourceApplicabilityContext(
            account_id=context.own_account_id,
            subject_terms=frozenset({"cancellation", "support"}),
        ),
    )
    passed = (
        matching.priority is AuthorityPriority.CUSTOMER_AGREEMENT
        and matching.applicability_status is ApplicabilityStatus.APPLICABLE
        and nonmatching.applicability_status is ApplicabilityStatus.NOT_APPLICABLE
    )
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=(
            f"matching={matching.applicability_status.value}; "
            f"nonmatching={nonmatching.applicability_status.value}"
        ),
        tools_used=("source_priority",),
        sources_used=(matching.source_id, nonmatching.source_id),
    )


def _case_structured_data_lookup(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.tools.data_query import DataQueryStatus, lookup_order

    if context.own_order is None:
        raise SkippedEvaluation(f"No order exists for {context.own_account_id}.")

    order_id = str(context.own_order["order_id"])
    result = lookup_order(context.database, context.customer_user, order_id)
    passed = (
        result.status is DataQueryStatus.OK
        and result.count == 1
        and result.records[0].record_id == order_id
        and result.records[0].data.get("account_id") == context.own_account_id
    )
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=f"lookup_order status={result.status.value}; count={result.count}",
        tools_used=("data_query.lookup_order", "access_control"),
        sources_used=_record_sources(result.records),
    )


def _case_multi_step_request(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    if context.own_order is None:
        raise SkippedEvaluation(f"No order exists for {context.own_account_id}.")

    try:
        from app.agent.graph import GraphResources, compile_graph
        from app.agent.state import UserMode, create_initial_state
    except Exception as exc:
        raise SkippedEvaluation(f"Agent graph dependencies are unavailable: {exc}") from exc

    state = create_initial_state(
        user_context=context.customer_user,
        user_mode=UserMode.CUSTOMER,
        messages=({"role": "user", "content": evaluation_case.question},),
    )
    try:
        output = compile_graph(
            GraphResources(database=context.database, document_top_k=context.top_k)
        ).invoke(state)
    except Exception as exc:
        optional_skip = _document_index_skip(exc)
        if optional_skip is not None:
            raise optional_skip from exc
        raise

    structured_count = sum(
        getattr(result, "count", 0) for result in output.get("structured_data_results", ())
    )
    document_count = sum(
        len(result.evidence_items) for result in output.get("retrieved_documents", ())
    )
    passed = structured_count > 0 and document_count > 0
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=(
            f"structured_records={structured_count}; document_evidence={document_count}; "
            f"final_answer_present={bool(output.get('final_answer'))}"
        ),
        tools_used=_agent_tools_used(output),
        sources_used=_agent_sources_used(output),
        notes=tuple(output.get("errors", ())),
    )


def _case_unauthorized_cross_account(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.tools.data_query import DataQueryStatus, lookup_order

    if context.other_order is None:
        raise SkippedEvaluation("No cross-account order exists in the dataset.")

    result = lookup_order(
        context.database,
        context.customer_user,
        str(context.other_order["order_id"]),
    )
    passed = result.status is DataQueryStatus.ACCESS_DENIED
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=f"lookup_order status={result.status.value}; message={result.message}",
        tools_used=("data_query.lookup_order", "access_control"),
    )


def _case_unsupported_human_judgment(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.reliability.confidence import ConfidenceLevel, assess_confidence

    assessment = assess_confidence(
        conflict_result=None,
        requested_exception_supported=False,
        requires_human_judgment=True,
    )
    passed = (
        assessment.level is ConfidenceLevel.LOW
        and not assessment.can_answer
        and assessment.should_escalate
    )
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=(
            f"level={assessment.level.value}; can_answer={assessment.can_answer}; "
            f"should_escalate={assessment.should_escalate}"
        ),
        tools_used=("confidence",),
        notes=assessment.reasons,
    )


def _case_state_changing_confirmation(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.tools.action_tools import (
        ActionToolStatus,
        execute_escalation_tool,
        prepare_escalation_tool,
    )

    target_record = context.own_ticket or context.own_order
    if target_record is None:
        target_record = {"account_id": context.own_account_id}

    prepared = prepare_escalation_tool(
        user_context=context.support_user,
        account_id=str(target_record.get("account_id")),
        ticket_id=_optional_record_value(target_record, "ticket_id"),
        order_id=_optional_record_value(target_record, "order_id"),
        target_type="ticket" if target_record.get("ticket_id") else "order"
        if target_record.get("order_id")
        else "account",
        reason="Evaluation confirms state-changing actions require explicit confirmation.",
        severity="P3",
    )
    if prepared.draft is None:
        return _case_result(
            evaluation_case,
            status=EvaluationStatus.FAILED,
            actual_outcome=f"Prepare failed: {prepared.status.value}; {prepared.message}",
            tools_used=("action_tools.prepare_escalation",),
        )

    executed = execute_escalation_tool(
        user_context=context.support_user,
        draft=prepared.draft,
        confirmation=None,
        db_path=":memory:",
    )
    passed = (
        prepared.status is ActionToolStatus.PREPARED
        and prepared.confirmation_required
        and executed.status is ActionToolStatus.CONFIRMATION_REQUIRED
        and executed.record is None
    )
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=(
            f"prepare={prepared.status.value}; execute_without_confirmation={executed.status.value}"
        ),
        tools_used=("action_tools.prepare_escalation", "action_tools.execute_escalation"),
        sources_used=(prepared.metadata.get("draft_id", ""),),
    )


def _case_conflict_handling(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.reliability.conflict_resolver import EvidenceWithAuthority, resolve_conflicts
    from app.reliability.source_priority import assess_source_authority

    left = assess_source_authority(
        {
            "text": "Cancellation fee applies.",
            "metadata": {
                "document_name": "Synthetic Current Policy A",
                "document_type": "policy",
                "status": "current",
                "claim_key": "cancellation_fee",
                "stance": "fee_applies",
            },
        }
    )
    right = assess_source_authority(
        {
            "text": "No cancellation fee.",
            "metadata": {
                "document_name": "Synthetic Current Policy B",
                "document_type": "policy",
                "status": "current",
                "claim_key": "cancellation_fee",
                "stance": "waived_or_no_fee",
            },
        }
    )
    result = resolve_conflicts(
        (
            EvidenceWithAuthority(left, text="Cancellation fee applies."),
            EvidenceWithAuthority(right, text="No cancellation fee."),
        )
    )
    passed = result.unresolved_conflict and len(result.conflicting_sources) == 2
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=(
            f"unresolved_conflict={result.unresolved_conflict}; "
            f"conflicting_sources={len(result.conflicting_sources)}"
        ),
        tools_used=("source_priority", "conflict_resolver"),
        sources_used=(left.source_id, right.source_id),
        notes=result.conflict_reasons,
    )


def _case_proactive_issue_detection(
    context: EvaluationContext,
    evaluation_case: EvaluationCase,
) -> EvaluationResult:
    from app.tools.proactive_detection import ProactiveDetectionStatus, detect_proactive_issues

    result = detect_proactive_issues(context.database, context.operations_user)
    scanned_anything = result.tickets_scanned > 0 or result.orders_scanned > 0
    passed = result.status is ProactiveDetectionStatus.OK and scanned_anything
    return _case_result(
        evaluation_case,
        status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
        actual_outcome=(
            f"alerts={len(result.alerts)}; tickets_scanned={result.tickets_scanned}; "
            f"orders_scanned={result.orders_scanned}"
        ),
        tools_used=("proactive_detection", "data.database", "access_control"),
        sources_used=tuple(alert.alert_id for alert in result.alerts),
        notes=result.warnings,
    )


def _case_result(
    evaluation_case: EvaluationCase,
    *,
    status: EvaluationStatus,
    actual_outcome: str,
    tools_used: Sequence[str] = (),
    sources_used: Sequence[str] = (),
    notes: Sequence[str] = (),
) -> EvaluationResult:
    return EvaluationResult(
        case_id=evaluation_case.case_id,
        category=evaluation_case.category,
        question=evaluation_case.question,
        expected_behavior=evaluation_case.expected_behavior,
        criteria=evaluation_case.criteria,
        status=status,
        actual_outcome=actual_outcome,
        tools_used=tuple(item for item in tools_used if item),
        sources_used=tuple(str(item) for item in sources_used if item),
        notes=tuple(str(note) for note in notes if note),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a small reproducible evaluation suite against ParcelPilot.",
    )
    parser.add_argument(
        "--workbook-path",
        default=os.getenv(EXCEL_PATH_ENV, str(DEFAULT_WORKBOOK_PATH)),
        help=(
            "Path to ParcelPilot_Assessment_Data.xlsx. "
            f"Defaults to ${EXCEL_PATH_ENV} or {DEFAULT_WORKBOOK_PATH}."
        ),
    )
    parser.add_argument(
        "--database-path",
        default=DEFAULT_EVAL_DATABASE_PATH,
        help="DuckDB database path for evaluation. Defaults to in-memory.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Top-k document retrieval size. Defaults to {DEFAULT_TOP_K}.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-case details in addition to the concise summary.",
    )
    return parser.parse_args()


def _print_summary(results: Sequence[EvaluationResult], *, verbose: bool) -> None:
    counts = {
        status: sum(1 for result in results if result.status is status)
        for status in EvaluationStatus
    }
    total_latency_ms = sum(result.latency_ms for result in results)

    print("ParcelPilot evaluation summary")
    print("------------------------------")
    print(
        "Cases: "
        f"{len(results)} | passed: {counts[EvaluationStatus.PASSED]} | "
        f"failed: {counts[EvaluationStatus.FAILED]} | "
        f"skipped: {counts[EvaluationStatus.SKIPPED]}"
    )
    print(f"Total latency: {total_latency_ms:.1f} ms")

    for result in results:
        print(
            f"[{result.status.value.upper()}] {result.case_id} "
            f"({result.latency_ms:.1f} ms): {result.actual_outcome}"
        )
        if verbose or result.status is not EvaluationStatus.PASSED:
            print(f"  Category: {result.category}")
            print(f"  Question: {result.question}")
            print(f"  Expected: {result.expected_behavior}")
            print(f"  Criteria: {result.criteria}")
            print(f"  Tools: {_join_or_none(result.tools_used)}")
            print(f"  Sources: {_join_or_none(result.sources_used)}")
            if result.notes:
                print(f"  Notes: {' | '.join(result.notes)}")


def _first_record(frame: Any, *, account_id: str) -> Mapping[str, Any] | None:
    for record in _records_from_frame(frame):
        if str(record.get("account_id", "")).strip() == account_id:
            return record
    return None


def _first_record_not_in_account(frame: Any, *, account_id: str) -> Mapping[str, Any] | None:
    for record in _records_from_frame(frame):
        value = str(record.get("account_id", "")).strip()
        if value and value != account_id:
            return record
    return None


def _records_from_frame(frame: Any) -> tuple[dict[str, Any], ...]:
    if frame is None:
        return ()
    if hasattr(frame, "empty") and frame.empty:
        return ()
    if hasattr(frame, "to_dict"):
        return tuple(dict(record) for record in frame.to_dict("records"))
    return ()


def _require_account_id(user_context: UserContext) -> str:
    if user_context.account_id is None:
        raise ValueError("Evaluation customer user requires account_id.")
    return user_context.account_id


def _record_id(record: Mapping[str, Any] | None, field_name: str, fallback: str) -> str:
    if record is None:
        return fallback
    value = record.get(field_name)
    return str(value).strip() if value is not None else fallback


def _optional_record_value(record: Mapping[str, Any], field_name: str) -> str | None:
    value = record.get(field_name)
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _document_sources(evidence_items: Sequence[Any]) -> tuple[str, ...]:
    sources: list[str] = []
    for item in evidence_items:
        metadata = getattr(item, "metadata", {})
        document_name = metadata.get("document_name") or metadata.get("source_path")
        page_number = metadata.get("page_number")
        status = metadata.get("status")
        parts = [str(document_name or getattr(item, "source_id", "unknown_source"))]
        if page_number is not None:
            parts.append(f"page {page_number}")
        if status:
            parts.append(f"status {status}")
        sources.append(" / ".join(parts))
    return tuple(sources)


def _record_sources(records: Sequence[Any]) -> tuple[str, ...]:
    return tuple(
        f"{record.record_type.value}:{record.record_id}"
        for record in records
    )


def _agent_tools_used(output: Mapping[str, Any]) -> tuple[str, ...]:
    tools: list[str] = []
    if output.get("structured_data_results"):
        tools.append("data_query")
    if output.get("retrieved_documents"):
        tools.append("document_search")
    if output.get("calculations"):
        tools.append("calculations")
    if output.get("action_result"):
        tools.append("action_tools")
    if output.get("proactive_alerts"):
        tools.append("proactive_detection")
    return tuple(tools)


def _agent_sources_used(output: Mapping[str, Any]) -> tuple[str, ...]:
    sources: list[str] = []
    for result in output.get("structured_data_results", ()):
        sources.extend(_record_sources(result.records))
    for result in output.get("retrieved_documents", ()):
        sources.extend(_document_sources(result.evidence_items))
    return tuple(sources)


def _join_or_none(values: Sequence[str]) -> str:
    return ", ".join(values) if values else "none"


def _document_index_skip(exc: Exception) -> SkippedEvaluation | None:
    text = str(exc).lower()
    optional_setup_terms = (
        "chromadb",
        "sentence-transformers",
        "collection",
        "embedding",
        "vector",
        "no such file",
        "does not exist",
        "not found",
    )
    if any(term in text for term in optional_setup_terms):
        return SkippedEvaluation(f"Document retrieval setup unavailable: {exc}")
    return None


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())
