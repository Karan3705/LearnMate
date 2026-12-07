import sys
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# load env
from dotenv import load_dotenv
load_dotenv()

# vector store
from vectorstore.vectordb import create_faiss_index
from vectorstore.retrieval import retrieve_documents
from vectorstore.bm25 import BM25Index
from vectorstore.rrf import reciprocal_rank_fusion
from vectorstore.retrieval_config import HybridRetrievalConfig
from vectorstore.retrieval_service import (
    SessionRetrievalIndex,
    retrieve_relevant_chunks,
)
from rag.query_rewriting import QueryRewriter

# ✅ NEW Gemini SDK
from google import genai


# -------------------------
# Configure Gemini
# -------------------------

API_KEY = os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
# Keep the rewrite default current without changing answer generation's default.
QUERY_REWRITE_MODEL = (
    os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
)

_GREETINGS = {
    "hi",
    "hello",
    "hey",
    "hi there",
    "hello there",
    "hey there",
    "good morning",
    "good afternoon",
    "good evening",
}
_THANKS = {
    "thanks",
    "thank you",
    "thanks a lot",
    "thank you so much",
    "many thanks",
    "much appreciated",
    "i appreciate it",
    "thanks for your help",
    "thank you for your help",
}
_SMALL_TALK = {
    "how are you",
    "how's it going",
    "what's up",
    "ok",
    "okay",
}


def _conversational_reply(query: str) -> Optional[str]:
    normalized = re.sub(r"[^\w\s']", "", query.casefold())
    normalized = " ".join(normalized.split())
    if normalized in _GREETINGS:
        greeting = normalized.capitalize()
        return f"{greeting}! What would you like to learn about your uploaded documents?"
    if normalized in _THANKS:
        return "You're welcome! What else would you like to explore in your documents?"
    if normalized in _SMALL_TALK:
        return "I'm here and ready to help you explore your uploaded documents."
    return None


# -------------------------
# QA PIPELINE
# -------------------------

def qa_pipeline(
    query: str,
    embedded_docs: List[Dict[str, Any]],
    index=None,
    bm25_index: Optional[BM25Index] = None,
    *,
    selected_document_ids: Optional[Set[str]] = None,
    user_id: Optional[str] = None,
    retrieval_index: Optional[SessionRetrievalIndex] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    conversational_reply = _conversational_reply(query)
    if conversational_reply is not None:
        return conversational_reply, []

    if not embedded_docs:
        return "I don't have enough information in the provided sources to answer this question.", []

    rewrite_plan = QueryRewriter(
        client=client,
        model_name=QUERY_REWRITE_MODEL,
    ).rewrite(query, conversation_history=conversation_history)

    config = HybridRetrievalConfig.from_env()
    if retrieval_index is not None:
        if user_id is None:
            raise ValueError("A session owner ID is required for scoped retrieval.")
        retrieved_docs = retrieve_relevant_chunks(
            query,
            selected_document_ids,
            user_id,
            config.final_top_k,
            retrieval_index=retrieval_index,
            dense_queries=rewrite_plan.dense_queries,
            bm25_queries=rewrite_plan.bm25_queries,
        )
        context_documents = list(retrieval_index.documents)
    else:
        context_documents = embedded_docs
        if selected_document_ids is not None:
            owned_document_ids = {
                document.get("document_id") for document in embedded_docs
            }
            if not selected_document_ids.issubset(owned_document_ids):
                raise PermissionError(
                    "Selected document IDs are not present in the provided collection."
                )
            context_documents = [
                document
                for document in embedded_docs
                if document.get("document_id") in selected_document_ids
            ]
        if not context_documents:
            return "I don't have enough information in the provided sources to answer this question.", []
        if index is None:
            index = create_faiss_index(context_documents)

        bm25_index = bm25_index or BM25Index(index_path=None)
        bm25_index.sync_documents(context_documents)
        result_lists = [
            retrieve_documents(
                search_query,
                index,
                context_documents,
                k=config.dense_top_k,
            )
            for search_query in rewrite_plan.dense_queries
        ]
        result_lists.extend(
            bm25_index.retrieve(
                search_query,
                k=config.bm25_top_k,
                document_ids=selected_document_ids,
            )
            for search_query in rewrite_plan.bm25_queries
        )
        retrieved_docs = reciprocal_rank_fusion(
            result_lists,
            top_k=config.final_top_k,
            rrf_k=config.rrf_k,
        )

    if not retrieved_docs:
        return "I don't have enough information in the provided sources to answer this question.", []

    # -------------------------
    # Step 3: Context
    # -------------------------

    max_len = int(os.getenv("MAX_CONTEXT_LENGTH", 2000))

    context = "\n".join([
        doc["text"][:max_len] for doc in retrieved_docs
    ])

        # -------------------------
    # Step 4: Load Prompt
    # -------------------------

    PROMPT_PATH = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "prompts",
        "qa_prompt.txt"
    )

    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    prompt = prompt_template.format(
        context=context,
        query=query,
        conversation_context=rewrite_plan.conversation_context,
    )

    # -------------------------
    # Step 5: Gemini Call
    # -------------------------

    try:
        if client is None:
            raise ValueError("GOOGLE_API_KEY not found")
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        answer = response.text.strip()

    except Exception as e:
        answer = f"Error: {str(e)}"

    return answer, retrieved_docs


# -------------------------
# SIMPLE API TEST
# -------------------------

if __name__ == "__main__":

    print("\n🔍 Testing Gemini API...\n")

    try:
        if client is None:
            raise ValueError("GOOGLE_API_KEY not found")
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents="Say hi"
        )

        print("✅ API Working!\n")
        print("Response:\n", response.text)

    except Exception as e:
        print("❌ API Error:")
        print(e)