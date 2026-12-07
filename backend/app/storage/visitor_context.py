import os
import time
from dataclasses import dataclass
from typing import Optional

import streamlit as st

from storage.document_repository import VisitorDocumentRepository
from storage.history_repository import VisitorHistoryRepository
from storage.supabase_storage import SupabaseStorage
from storage.visitor_identity import (
    InvalidVisitorToken,
    VisitorIdentity,
    create_visitor_token,
    refresh_visitor_token,
    verify_visitor_token,
)
from storage.visitor_token_component import browser_visitor_token


TOKEN_MISSING = "__LEARNMATE_VISITOR_TOKEN_MISSING__"
TOKEN_STORAGE_UNAVAILABLE = "__LEARNMATE_VISITOR_TOKEN_STORAGE_UNAVAILABLE__"
TOKEN_REFRESH_WINDOW_SECONDS = 7 * 24 * 60 * 60
VISITOR_TOUCH_INTERVAL_SECONDS = 60 * 60


@dataclass(frozen=True)
class VisitorContext:
    identity: VisitorIdentity
    storage: SupabaseStorage
    documents: VisitorDocumentRepository
    history: VisitorHistoryRepository


def _setting(name: str, default: str = "") -> str:
    environment_value = os.getenv(name)
    if environment_value:
        return environment_value
    try:
        secret_value = st.secrets.get(name, default)
    except FileNotFoundError:
        return default
    return str(secret_value) if secret_value else default


def _replace_visitor_state(new_scope: str) -> None:
    previous_scope = st.session_state.get("visitor_scope")
    if previous_scope and previous_scope != new_scope:
        visitor_state_keys = (
            "pipeline_ready",
            "embedded_docs",
            "doc_summary",
            "available_sources",
            "source_titles",
            "selected_sources",
            "selected_document_ids",
            "qa_selected_document_ids",
            "quiz_selected_document_ids",
            "chat_history",
            "quiz_text",
            "quiz_parsed",
            "quiz_user_answers",
            "quiz_result",
            "quiz_id",
            "quiz_record",
            "quiz_history",
            "quiz_history_scope",
            "quiz_raw",
            "quiz_questions",
            "quiz_answers",
            "quiz_submitted",
            "quiz_score",
            "quiz_selected_document_ids",
            "retrieval_cache",
            "visitor_last_touch",
            "history_loaded_scope",
        )
        for key in visitor_state_keys:
            st.session_state.pop(key, None)


def initialize_visitor_context() -> VisitorContext:
    """Resolve the signed browser token and construct server-only storage helpers."""
    for setting_name in (
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "MAX_CONTEXT_LENGTH",
        "TOP_K",
        "DENSE_TOP_K",
        "BM25_TOP_K",
        "FINAL_TOP_K",
        "RRF_K",
    ):
        value = _setting(setting_name)
        if value:
            os.environ.setdefault(setting_name, value)

    token_secret = _setting("VISITOR_TOKEN_SECRET")
    if len(token_secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "Set VISITOR_TOKEN_SECRET to a random value of at least 32 bytes."
        )

    pending_token: Optional[str] = st.session_state.get("_visitor_token_pending")
    browser_token = browser_visitor_token(issued_token=pending_token)
    if browser_token == TOKEN_STORAGE_UNAVAILABLE:
        raise RuntimeError(
            "Browser storage is unavailable; enable local storage for this site."
        )
    if browser_token == TOKEN_MISSING:
        if pending_token is None:
            st.session_state["_visitor_token_pending"] = create_visitor_token(
                token_secret
            )
            st.rerun()
        st.stop()
    if not isinstance(browser_token, str):
        raise RuntimeError("The browser returned an invalid visitor token.")

    try:
        identity = verify_visitor_token(browser_token, token_secret)
    except InvalidVisitorToken:
        replacement = create_visitor_token(token_secret)
        st.session_state["_visitor_token_pending"] = replacement
        st.rerun()

    if pending_token and browser_token != pending_token:
        st.stop()
    if identity.expires_at - int(time.time()) < TOKEN_REFRESH_WINDOW_SECONDS:
        replacement = refresh_visitor_token(identity, token_secret)
        st.session_state["_visitor_token_pending"] = replacement
        st.rerun()

    _replace_visitor_state(identity.scope)
    st.session_state["visitor_scope"] = identity.scope
    st.session_state["visitor_token"] = identity.token
    if pending_token == identity.token:
        st.session_state.pop("_visitor_token_pending", None)

    supabase_url = _setting("SUPABASE_URL")
    service_role_key = _setting("SUPABASE_SERVICE_ROLE_KEY")
    bucket = _setting("SUPABASE_STORAGE_BUCKET", "learnmate-private")
    storage = SupabaseStorage(supabase_url, service_role_key, bucket)

    last_touch = float(st.session_state.get("visitor_last_touch", 0))
    if time.time() - last_touch >= VISITOR_TOUCH_INTERVAL_SECONDS:
        storage.touch_visitor(identity.scope)
        st.session_state["visitor_last_touch"] = time.time()

    return VisitorContext(
        identity=identity,
        storage=storage,
        documents=VisitorDocumentRepository(storage, identity.scope),
        history=VisitorHistoryRepository(storage, identity.scope),
    )
