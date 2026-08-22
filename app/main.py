"""Streamlit UI for ParcelPilot AI Support Copilot."""

from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Streamlit launches this file directly, so make the repo root importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.agent.graph import GraphResources, compile_graph
from app.agent.state import TrustedConfirmationState, UserMode, create_initial_state
from app.data.database import ParcelPilotDatabase, ParcelPilotDatabaseError
from app.data.loader import DEFAULT_WORKBOOK_PATH, ParcelPilotDataError
from app.llm.groq_client import (
    GroqClientError,
    MissingGroqAPIKeyError,
    get_groq_llm,
)
from app.security.authentication import (
    UserContext,
    authenticate_demo_user,
    get_demo_users,
)
from app.security.permissions import Permission
from app.security.roles import INTERNAL_ROLES, Role
from app.tools.action_tools import (
    ActionToolStatus,
    VerifiedActionConfirmation,
)


APP_TITLE = "ParcelPilot AI Support Copilot"
CHAT_STATE_KEY = "parcelpilot_graph_state"
CHAT_MESSAGES_KEY = "parcelpilot_chat_messages"
USER_ID_STATE_KEY = "parcelpilot_user_id"
TOOL_ACTIVITY_KEY = "parcelpilot_tool_activity"
TURN_SCOPED_STATE_KEYS: frozenset[str] = frozenset(
    {
        "current_intent",
        "identified_account_id",
        "identified_order_id",
        "identified_ticket_id",
        "retrieved_documents",
        "structured_data_results",
        "calculations",
        "proactive_alerts",
        "source_assessments",
        "conflicts",
        "confidence_assessment",
        "citations",
        "requested_action",
        "action_result",
        "escalation_recommended",
        "final_answer",
        "errors",
        "workflow_phase",
    }
)


def main() -> None:
    """Render the Streamlit application."""

    st.set_page_config(page_title=APP_TITLE, page_icon="PP", layout="wide")
    st.title(APP_TITLE)
    st.caption("One copilot interface for customer support and internal operations.")

    user_context = _render_sidebar()
    _ensure_session_state(user_context)

    resources = _build_resources()
    _render_resource_warnings(resources)

    left_column, right_column = st.columns([0.68, 0.32], gap="large")
    with left_column:
        _render_chat(resources, user_context)
    with right_column:
        _render_context_panels(user_context, resources)


def _render_sidebar() -> UserContext:
    st.sidebar.header("Demo Login")
    demo_users = get_demo_users()
    labels = {
        user.user_id: f"{user.display_name} ({user.role.value})"
        for user in demo_users
    }
    user_ids = [user.user_id for user in demo_users]
    selected_user_id = st.sidebar.selectbox(
        "Choose demo user",
        user_ids,
        format_func=lambda user_id: labels[user_id],
        key=USER_ID_STATE_KEY,
    )
    user_context = authenticate_demo_user(selected_user_id)

    st.sidebar.divider()
    st.sidebar.subheader("Session Context")
    st.sidebar.write(f"**User:** {user_context.display_name}")
    st.sidebar.write(f"**Role:** `{user_context.role.value}`")

    if user_context.role is Role.CUSTOMER:
        st.sidebar.write(f"**Customer account:** `{user_context.account_id}`")
        st.sidebar.info("Customer mode is locked to this user's own account.")
    else:
        st.sidebar.write("**Authorized accounts:**")
        st.sidebar.code(", ".join(sorted(user_context.authorized_account_ids)))
        st.sidebar.caption("Internal account scope is defined by mocked authentication.")

    if st.sidebar.button("Reset chat", use_container_width=True):
        _reset_session_state(user_context)
        st.rerun()

    return user_context


def _ensure_session_state(user_context: UserContext) -> None:
    previous_user_id = st.session_state.get("_active_authenticated_user_id")
    if previous_user_id != user_context.user_id:
        _reset_session_state(user_context)
        st.session_state["_active_authenticated_user_id"] = user_context.user_id

    if CHAT_MESSAGES_KEY not in st.session_state:
        st.session_state[CHAT_MESSAGES_KEY] = []
    if TOOL_ACTIVITY_KEY not in st.session_state:
        st.session_state[TOOL_ACTIVITY_KEY] = []
    if CHAT_STATE_KEY not in st.session_state:
        st.session_state[CHAT_STATE_KEY] = create_initial_state(
            user_context=user_context,
            user_mode=_user_mode(user_context),
            messages=[],
        )


def _reset_session_state(user_context: UserContext) -> None:
    st.session_state[CHAT_MESSAGES_KEY] = []
    st.session_state[TOOL_ACTIVITY_KEY] = []
    st.session_state[CHAT_STATE_KEY] = create_initial_state(
        user_context=user_context,
        user_mode=_user_mode(user_context),
        messages=[],
    )


def _build_resources() -> GraphResources:
    database = _load_database()
    llm = _load_llm()
    return GraphResources(database=database, llm=llm)


@st.cache_resource(show_spinner=False)
def _load_database() -> ParcelPilotDatabase | None:
    try:
        return ParcelPilotDatabase.from_workbook(DEFAULT_WORKBOOK_PATH)
    except (ParcelPilotDataError, ParcelPilotDatabaseError, ImportError) as exc:
        st.session_state["_database_error"] = str(exc)
        return None
    except Exception as exc:
        st.session_state["_database_error"] = f"Unable to initialize data layer: {exc}"
        return None


@st.cache_resource(show_spinner=False)
def _load_llm() -> Any | None:
    try:
        return get_groq_llm()
    except MissingGroqAPIKeyError as exc:
        st.session_state["_llm_warning"] = str(exc)
        return None
    except GroqClientError as exc:
        st.session_state["_llm_warning"] = f"LLM unavailable: {exc}"
        return None
    except Exception as exc:
        st.session_state["_llm_warning"] = f"LLM service unavailable: {exc}"
        return None


def _render_resource_warnings(resources: GraphResources) -> None:
    llm_warning = st.session_state.get("_llm_warning")
    database_error = st.session_state.get("_database_error")
    if llm_warning:
        st.warning(
            "Groq is not fully configured. The app will use deterministic fallback "
            f"where possible. Details: {llm_warning}",
            icon="⚠️",
        )
    if database_error or resources.database is None:
        st.error(
            "Structured workbook data is unavailable. Place the assessment workbook "
            f"at `{DEFAULT_WORKBOOK_PATH}` and install required dependencies. "
            f"Details: {database_error or 'database not initialized'}",
            icon="⚠️",
        )


def _render_chat(resources: GraphResources, user_context: UserContext) -> None:
    st.subheader("Chat")
    _render_chat_history(user_context)
    _render_pending_action_controls(resources)

    prompt = st.chat_input("Ask about orders, tickets, policies, agreements, or operations...")
    if prompt:
        _handle_user_message(prompt, resources)
        st.rerun()


def _render_chat_history(user_context: UserContext) -> None:
    show_internal_details = _is_internal_user(user_context)
    for message in st.session_state.get(CHAT_MESSAGES_KEY, []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if show_internal_details and message.get("details"):
                with st.expander("Evidence and tool activity", expanded=False):
                    _render_message_details(message["details"])


def _handle_user_message(prompt: str, resources: GraphResources) -> None:
    _append_chat_message("user", prompt)
    st.session_state[TOOL_ACTIVITY_KEY] = _predicted_tool_activity(prompt)

    if _pending_action_confirmation_requested(prompt):
        state = dict(st.session_state[CHAT_STATE_KEY])
        if state.get("pending_action") is not None:
            _confirm_pending_action(resources)
            return

    graph_state = _new_turn_graph_state(st.session_state[CHAT_STATE_KEY])
    graph_state["messages"] = [*list(graph_state.get("messages", [])), prompt]
    graph_state["user_context"] = st.session_state[CHAT_STATE_KEY]["user_context"]
    graph_state["user_mode"] = st.session_state[CHAT_STATE_KEY]["user_mode"]

    result_state = _invoke_graph_with_status(
        graph_state,
        resources,
        title="ParcelPilot is checking the backend...",
        query_text=prompt,
    )
    st.session_state[CHAT_STATE_KEY] = result_state
    _append_assistant_from_state(result_state)


def _invoke_graph_with_status(
    graph_state: dict[str, Any],
    resources: GraphResources,
    *,
    title: str,
    query_text: str | None = None,
    activities: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Invoke the agent while showing visible progress in the Streamlit UI."""

    displayed_query = _status_query_text(query_text or _latest_graph_message(graph_state))
    activity_items = tuple(
        activities
        or st.session_state.get(TOOL_ACTIVITY_KEY)
        or ("Selecting the right ParcelPilot tools...",)
    )
    status_factory = getattr(st, "status", None)
    if callable(status_factory):
        with status_factory(title, expanded=True) as status:
            st.markdown(f"**Processing query:** {_truncate_for_status(displayed_query)}")
            st.caption("Please wait while I check authorized data and tools.")
            for item in activity_items:
                st.write(f"- {item}")
            result = _invoke_graph(graph_state, resources)
            if result.get("errors"):
                status.update(label="Finished with warnings", state="error", expanded=False)
            else:
                status.update(label="Finished checking ParcelPilot data", state="complete", expanded=False)
            return result

    with st.spinner(title):
        st.markdown(f"**Processing query:** {_truncate_for_status(displayed_query)}")
        st.caption("Please wait while I check authorized data and tools.")
        for item in activity_items:
            st.write(f"- {item}")
        return _invoke_graph(graph_state, resources)


def _invoke_graph(graph_state: dict[str, Any], resources: GraphResources) -> dict[str, Any]:
    try:
        app = compile_graph(resources)
        result = app.invoke(graph_state)
    except Exception as exc:
        result = {
            **graph_state,
            "final_answer": _friendly_error(exc),
            "errors": (*tuple(graph_state.get("errors", ())), str(exc)),
        }
    return dict(result)


def _latest_graph_message(graph_state: dict[str, Any]) -> str:
    messages = list(graph_state.get("messages", []) or [])
    if not messages:
        return "Current request"
    latest = messages[-1]
    if isinstance(latest, str):
        return latest
    content = getattr(latest, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(latest, dict):
        value = latest.get("content")
        return str(value) if value is not None else "Current request"
    return str(latest)


def _status_query_text(value: str | None) -> str:
    normalized = str(value or "").strip()
    return normalized or "Current request"


def _truncate_for_status(value: str, limit: int = 180) -> str:
    normalized = re.sub(r"\s+", " ", value).strip()
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."


def _new_turn_graph_state(state: dict[str, Any]) -> dict[str, Any]:
    """Clear request-scoped state while preserving useful conversation context."""

    next_state = dict(state)
    for key in TURN_SCOPED_STATE_KEYS:
        next_state.pop(key, None)
    next_state["confirmation_required"] = False
    next_state["trusted_confirmation"] = None
    next_state["confirmed_action_id"] = None
    return next_state


def _append_assistant_from_state(state: dict[str, Any]) -> None:
    answer = str(state.get("final_answer") or "I could not produce a response.")
    show_internal_details = _is_internal_user(state.get("user_context"))
    if not show_internal_details:
        answer = _customer_visible_answer(answer)
    details = (
        _state_details(state)
        if show_internal_details and not _answer_already_includes_evidence(answer)
        else {}
    )
    _append_chat_message("assistant", answer, details=details)


def _append_chat_message(
    role: str,
    content: str,
    *,
    details: dict[str, Any] | None = None,
) -> None:
    st.session_state.setdefault(CHAT_MESSAGES_KEY, []).append(
        {
            "role": role,
            "content": content,
            "details": details or {},
        }
    )


def _render_pending_action_controls(resources: GraphResources) -> None:
    state = st.session_state.get(CHAT_STATE_KEY, {})
    pending_action = state.get("pending_action")
    if pending_action is None:
        return

    st.warning("A state-changing action is prepared but not executed.", icon="⚠️")
    _render_action_summary(pending_action.action_result)

    confirm_col, cancel_col = st.columns(2)
    with confirm_col:
        if st.button("Confirm action", type="primary", use_container_width=True):
            _confirm_pending_action(resources)
            st.rerun()
    with cancel_col:
        if st.button("Cancel action", use_container_width=True):
            _cancel_pending_action()
            st.rerun()


def _confirm_pending_action(resources: GraphResources) -> None:
    state = dict(st.session_state[CHAT_STATE_KEY])
    pending_action = state.get("pending_action")
    if pending_action is None:
        return

    user_context: UserContext = state["user_context"]
    action_kind = pending_action.action_result.action_kind
    draft = pending_action.action_result.draft
    if draft is None:
        _append_chat_message("assistant", "No prepared action draft is available to confirm.")
        return

    confirmation = VerifiedActionConfirmation(
        action_kind=action_kind,
        draft_id=pending_action.action_id,
        confirmation_token=getattr(draft, "confirmation_token"),
        confirmed_by=user_context.user_id,
        confirmed_at=datetime.now(timezone.utc),
    )
    state["trusted_confirmation"] = TrustedConfirmationState(
        confirmed_action_id=pending_action.action_id,
        verified_confirmation=confirmation,
    )
    state["confirmed_action_id"] = pending_action.action_id
    state["final_answer"] = None
    st.session_state[TOOL_ACTIVITY_KEY] = [f"Executing {action_kind.value} after trusted UI confirmation..."]

    result_state = _invoke_graph_with_status(
        state,
        resources,
        title="Executing the confirmed action...",
        query_text=f"Confirm {action_kind.value} {pending_action.action_id}",
    )
    if result_state.get("action_result") and not result_state.get("confirmation_required"):
        result_state["pending_action"] = None
        result_state["trusted_confirmation"] = None
    st.session_state[CHAT_STATE_KEY] = result_state
    _append_assistant_from_state(result_state)


def _cancel_pending_action() -> None:
    state = dict(st.session_state[CHAT_STATE_KEY])
    state["pending_action"] = None
    state["trusted_confirmation"] = None
    state["confirmed_action_id"] = None
    state["confirmation_required"] = False
    state["final_answer"] = "Canceled. No action was executed."
    st.session_state[CHAT_STATE_KEY] = state
    _append_chat_message("assistant", "Canceled. No action was executed.")


def _pending_action_confirmation_requested(prompt: str) -> bool:
    normalized = prompt.strip().lower()
    return normalized in {"yes", "y", "confirm", "confirmed", "please do", "proceed", "ok", "okay"}


def _render_context_panels(user_context: UserContext, resources: GraphResources) -> None:
    if not _is_internal_user(user_context):
        st.subheader("Customer Mode")
        st.caption("Evidence and internal tool activity are visible to ParcelPilot employees only.")
        return

    _render_tool_activity_panel()
    _render_sources_panel()
    _render_proactive_panel(user_context, resources)


def _render_tool_activity_panel() -> None:
    st.subheader("Tool Activity")
    activity = st.session_state.get(TOOL_ACTIVITY_KEY, [])
    if not activity:
        st.caption("Tool activity will appear here after a request.")
        return
    for item in activity:
        st.write(f"- {item}")


def _render_sources_panel() -> None:
    st.subheader("Evidence")
    state = st.session_state.get(CHAT_STATE_KEY, {})
    citations = state.get("citations") or ()
    if citations:
        for citation in citations:
            st.write(f"- {citation.label}")
    else:
        st.caption("No citations collected yet.")

    with st.expander("Latest state summary", expanded=False):
        _render_message_details(_state_details(state))


def _render_proactive_panel(user_context: UserContext, resources: GraphResources) -> None:
    if user_context.role not in INTERNAL_ROLES:
        return

    st.subheader("Proactive Alerts")
    if Permission.VIEW_PROACTIVE_ALERTS not in user_context.permissions:
        st.caption("This internal user is not configured for proactive alerts.")
        return

    if st.button("Retrieve proactive alerts", use_container_width=True):
        state = dict(st.session_state[CHAT_STATE_KEY])
        state["messages"] = [*list(state.get("messages", [])), "Show proactive alerts"]
        state["current_intent"] = None
        state["final_answer"] = None
        st.session_state[TOOL_ACTIVITY_KEY] = ["Scanning authorized accounts for proactive operational alerts..."]
        result_state = _invoke_graph_with_status(
            state,
            resources,
            title="Scanning for proactive issues...",
            query_text="Show proactive alerts",
        )
        st.session_state[CHAT_STATE_KEY] = result_state
        _append_assistant_from_state(result_state)
        st.rerun()

    proactive_result = st.session_state.get(CHAT_STATE_KEY, {}).get("proactive_alerts")
    if proactive_result is None:
        st.caption("No proactive scan has been run in this session.")
        return

    st.write(f"Alerts found: **{len(proactive_result.alerts)}**")
    for alert in proactive_result.alerts:
        with st.expander(f"{alert.severity.value.upper()} | {alert.alert_type.value}"):
            st.write(f"Alert ID: `{alert.alert_id}`")
            st.write("Affected accounts: " + ", ".join(alert.affected_accounts or ("none",)))
            st.write("Affected tickets: " + ", ".join(alert.affected_ticket_ids or ("none",)))
            st.json(alert.supporting_metrics)


def _render_action_summary(action_result: Any) -> None:
    draft = action_result.draft
    st.write(f"**Action type:** `{action_result.action_kind.value}`")
    if draft is not None:
        summary = {
            "draft_id": _draft_id_from_action_result(action_result),
            "reason": getattr(draft, "reason", getattr(draft, "description", None)),
            "account_id": getattr(draft, "target_account_id", getattr(draft, "account_id", None)),
            "order_id": getattr(draft, "target_order_id", getattr(draft, "order_id", None)),
            "ticket_id": getattr(draft, "target_ticket_id", getattr(draft, "ticket_id", None)),
            "severity": getattr(getattr(draft, "severity", None), "value", getattr(draft, "severity", None)),
        }
        st.json({key: value for key, value in summary.items() if value is not None})
    st.caption("Only the Confirm button creates trusted confirmation state.")


def _render_message_details(details: dict[str, Any]) -> None:
    activity = details.get("tool_activity") or ()
    if activity:
        st.markdown("**Tool activity**")
        for item in activity:
            st.write(f"- {item}")

    citations = details.get("citations") or ()
    if citations:
        st.markdown("**Sources**")
        for item in citations:
            st.write(f"- {item}")

    structured = details.get("structured_results") or ()
    if structured:
        st.markdown("**Structured data results**")
        for item in structured:
            st.write(f"- {item}")

    calculations_used = details.get("calculations") or ()
    if calculations_used:
        st.markdown("**Calculations**")
        for item in calculations_used:
            st.write(f"- {item}")

    errors = details.get("errors") or ()
    if errors:
        st.markdown("**Warnings/errors**")
        for item in errors:
            st.write(f"- {item}")


def _state_details(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool_activity": tuple(st.session_state.get(TOOL_ACTIVITY_KEY, ())),
        "citations": tuple(citation.label for citation in state.get("citations", ()) or ()),
        "structured_results": _structured_result_labels(state),
        "calculations": tuple(
            result.calculation for result in state.get("calculations", ()) or ()
        ),
        "errors": tuple(state.get("errors", ()) or ()),
    }


def _answer_already_includes_evidence(answer: str) -> bool:
    lowered = answer.lower()
    return any(
        marker in lowered
        for marker in (
            "sources:",
            "tool activity",
            "structured data results",
            "evidence",
        )
    )


def _customer_visible_answer(answer: str) -> str:
    """Remove source/evidence details from customer-visible assistant text."""

    without_inline_sources = re.sub(
        r"\s+(?:source|sources|citation|citations)\s*:\s+.*$",
        "",
        answer,
        flags=re.IGNORECASE | re.DOTALL,
    )
    visible_lines: list[str] = []
    for line in without_inline_sources.splitlines():
        normalized = line.strip().lstrip("*_").strip().lower()
        if normalized.startswith(
            (
                "source:",
                "sources:",
                "citation:",
                "citations:",
                "evidence:",
                "tool activity:",
                "structured data results:",
            )
        ):
            continue
        visible_lines.append(line)

    cleaned = "\n".join(visible_lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned or "I could not produce a customer-visible response."


def _structured_result_labels(state: dict[str, Any]) -> tuple[str, ...]:
    labels: list[str] = []
    for result in state.get("structured_data_results", ()) or ():
        labels.append(f"{result.operation}: {result.status.value} ({result.count} record(s))")
    return tuple(labels)


def _predicted_tool_activity(prompt: str) -> list[str]:
    lowered = prompt.lower()
    activity: list[str] = []
    if "ord-" in lowered or "order" in lowered:
        activity.append("Looking up order...")
    if "tck-" in lowered or "ticket" in lowered:
        activity.append("Looking up ticket...")
    if "acct-" in lowered or "account" in lowered:
        activity.append("Checking account context...")
    if any(term in lowered for term in ("agreement", "contract", "customer-specific")):
        activity.append("Searching customer agreement...")
    if any(term in lowered for term in ("policy", "sop", "cancel", "credit")):
        activity.append("Checking current policy/SOP documents...")
    if any(term in lowered for term in ("delay", "sla", "elapsed", "remaining")):
        activity.append("Running deterministic time calculations...")
    if "escalat" in lowered or "follow-up" in lowered or "follow up" in lowered:
        activity.append("Preparing action draft only; confirmation is required...")
    return activity or ["Understanding request and selecting appropriate tools..."]


def _draft_id_from_action_result(action_result: Any) -> str | None:
    draft = action_result.draft
    if draft is None:
        return None
    for attribute in ("escalation_id", "update_id", "followup_id"):
        value = getattr(draft, attribute, None)
        if value:
            return str(value)
    return None


def _user_mode(user_context: UserContext) -> UserMode:
    return UserMode.CUSTOMER if user_context.role is Role.CUSTOMER else UserMode.INTERNAL


def _is_internal_user(user_context: Any) -> bool:
    return isinstance(user_context, UserContext) and user_context.role in INTERNAL_ROLES


def _friendly_error(exc: Exception) -> str:
    text = str(exc)
    if "GROQ_API_KEY" in text:
        return "Groq is not configured. Add `GROQ_API_KEY` to enable LLM responses."
    if "Workbook" in text or "workbook" in text or "pandas" in text:
        return "The assessment data workbook is unavailable or dependencies are missing."
    if "not authorized" in text.lower():
        return "You are not authorized to access this resource."
    return f"Something went wrong while processing the request: {text}"


if __name__ == "__main__":
    main()
