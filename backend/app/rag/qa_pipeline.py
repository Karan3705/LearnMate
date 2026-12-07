import sys
import os
import secrets
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# load env
from dotenv import load_dotenv
load_dotenv()

from vectorstore.retrieval_service import (
    SessionRetrievalIndex,
    retrieve_relevant_chunks,
)
from vectorstore.retrieval_config import HybridRetrievalConfig
from rag.query_rewriting import QueryRewriter

# ✅ NEW Gemini SDK
from google import genai


# -------------------------
# Configure Gemini
# -------------------------

API_KEY = os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


# -------------------------
# QA PIPELINE
# -------------------------

def qa_pipeline(
    query: str,
    embedded_docs: List[Dict[str, Any]],
    selected_document_ids: Optional[Iterable[str]] = None,
    user_id: Optional[str] = None,
    retrieval_index: Optional[SessionRetrievalIndex] = None,
    conversation_history: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    config = HybridRetrievalConfig.from_env()
    if retrieval_index is None:
        user_id = secrets.token_urlsafe(32)
        retrieval_index = SessionRetrievalIndex(user_id)
        retrieval_index.sync_documents(embedded_docs)
    elif user_id is None:
        raise ValueError("user_id is required with a session retrieval index")
    else:
        retrieval_index.authorize(user_id)
        retrieval_index.sync_documents(embedded_docs)

    rewrite_plan = QueryRewriter(
        client=client,
        model_name=MODEL_NAME,
    ).rewrite(
        query,
        conversation_history=conversation_history,
    )
    retrieved_docs = retrieve_relevant_chunks(
        query,
        selected_document_ids,
        user_id,
        config.final_top_k,
        retrieval_index=retrieval_index,
        dense_queries=rewrite_plan.dense_queries,
        bm25_queries=rewrite_plan.bm25_queries,
    )

    # bail early if nothing passed the similarity threshold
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