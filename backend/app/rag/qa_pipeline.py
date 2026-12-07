import sys
import os
from typing import Any, Dict, List, Optional, Tuple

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
    index=None,
    bm25_index: Optional[BM25Index] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    if not embedded_docs:
        return "I don't have enough information in the provided sources to answer this question.", []
    if index is None:
        index = create_faiss_index(embedded_docs)

    # -------------------------
    # Step 2: Retrieval
    # -------------------------

    config = HybridRetrievalConfig.from_env()
    bm25_index = bm25_index or BM25Index(index_path=None)
    bm25_index.sync_documents(embedded_docs)
    dense_docs = retrieve_documents(
        query, index, embedded_docs, k=config.dense_top_k
    )
    bm25_docs = bm25_index.retrieve(query, k=config.bm25_top_k)
    retrieved_docs = reciprocal_rank_fusion(
        [dense_docs, bm25_docs],
        top_k=config.final_top_k,
        rrf_k=config.rrf_k,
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