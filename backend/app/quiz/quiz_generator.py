import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from google import genai

from rag.query_rewriting import QueryRewriter
from vectorstore.bm25 import BM25Index
from vectorstore.document_ids import with_document_ids
from vectorstore.retrieval import retrieve_documents
from vectorstore.retrieval_config import HybridRetrievalConfig
from vectorstore.retrieval_service import (
    SessionRetrievalIndex,
    retrieve_relevant_chunks,
)
from vectorstore.rrf import reciprocal_rank_fusion
from vectorstore.vectordb import create_faiss_index


_QUESTION_HEADER = re.compile(
    r"^\s*Question\s+\d+\s*[:.)-]\s*(.*)$",
    flags=re.IGNORECASE,
)
_OPTION_OR_ANSWER = re.compile(
    r"^\s*(?:[A-D][.)]\s*|Answer\s*:|Explanation\s*:|Source\s+chunk\s*:)",
    flags=re.IGNORECASE,
)
_STOP_WORDS = {
    "a", "an", "are", "as", "does", "do", "for", "how", "is", "of",
    "the", "to", "was", "were", "what", "why",
}


def build_retrieval_queries(
    topic: str,
    additional_queries: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return bounded, distinct topic queries for quiz retrieval."""
    queries = [topic.strip()]
    parts = re.split(r"\s+(?:and|&)\s+", topic.strip(), flags=re.IGNORECASE)
    if len(parts) > 1:
        queries.extend(part.strip() for part in parts)
    elif re.fullmatch(r"operating systems?", topic.strip(), flags=re.IGNORECASE):
        queries.extend(
            [
                f"{topic} CPU scheduling",
                f"{topic} memory management",
                f"{topic} file systems, synchronization, and deadlocks",
            ]
        )
    queries.extend(additional_queries or [])

    unique_queries = []
    seen = set()
    for candidate in queries:
        if not isinstance(candidate, str):
            continue
        normalized = " ".join(candidate.split())
        key = normalized.casefold()
        if normalized and key not in seen:
            unique_queries.append(normalized)
            seen.add(key)
    return unique_queries


def _normalized_question(block: str) -> Set[str]:
    question_lines = []
    found_header = False
    for line in block.splitlines():
        header = _QUESTION_HEADER.match(line)
        if header:
            found_header = True
            if header.group(1).strip():
                question_lines.append(header.group(1).strip())
            continue
        if not found_header:
            continue
        if _OPTION_OR_ANSWER.match(line):
            break
        if line.strip():
            question_lines.append(line.strip())

    words = re.findall(r"[a-z0-9]+", " ".join(question_lines).casefold())
    normalized = []
    for word in words:
        if word.endswith("ies") and len(word) > 5:
            word = word[:-3] + "y"
        elif word.endswith("ing") and len(word) > 6:
            word = word[:-3]
        elif word.endswith("es") and len(word) > 5:
            word = word[:-2]
        elif word.endswith("s") and len(word) > 4:
            word = word[:-1]
        if word not in _STOP_WORDS:
            normalized.append(word)
    return set(normalized)


def _deduplicate_quiz_questions(
    quiz_text: str,
    max_questions: int,
) -> str:
    """Remove repeated questions and source annotations from generated text."""
    if max_questions <= 0:
        return ""

    blocks = re.split(
        r"(?m)(?=^\s*Question\s+\d+\s*[:.)-])",
        quiz_text.strip(),
    )
    accepted = []
    seen_questions = []

    for block in blocks:
        cleaned_lines = [
            line
            for line in block.splitlines()
            if not re.match(r"^\s*Source\s+chunk\s*:", line, re.IGNORECASE)
        ]
        cleaned_block = "\n".join(cleaned_lines).strip()
        header_index = next(
            (
                index
                for index, line in enumerate(cleaned_lines)
                if _QUESTION_HEADER.match(line)
            ),
            None,
        )
        if header_index is None:
            if cleaned_block and not accepted:
                accepted.append(cleaned_block)
            continue

        normalized_question = _normalized_question(cleaned_block)
        if normalized_question and any(
            len(normalized_question.intersection(previous))
            / len(normalized_question.union(previous))
            >= 0.8
            for previous in seen_questions
        ):
            continue
        if normalized_question:
            seen_questions.append(normalized_question)

        cleaned_lines[header_index] = re.sub(
            r"(?i)Question\s+\d+",
            f"Question {len(accepted) + 1}",
            cleaned_lines[header_index],
            count=1,
        )
        accepted.append("\n".join(cleaned_lines).strip())
        if len(accepted) >= max_questions:
            break

    return "\n\n".join(accepted)


class QuizGenerator:
    """Generate quizzes from chunks returned by the shared retrieval service."""

    def __init__(self) -> None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found")
        self.client = genai.Client(api_key=api_key)
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def get_difficulty(self, level: str) -> str:
        if level == "easy":
            return "only easy, simple factual questions"
        if level == "medium":
            return "only medium, conceptual understanding questions"
        if level == "hard":
            return "only hard, analytical and tricky questions"
        if level in ("mix", "dynamic"):
            return "a balanced mix of easy, medium, and hard questions"
        return "general questions"

    @staticmethod
    def filter_docs(
        docs: Sequence[Dict[str, Any]],
        sources: Optional[Iterable[str]],
    ) -> List[Dict[str, Any]]:
        if sources is None:
            return list(docs)

        selected_sources = set(sources)
        filtered = []
        for document in docs:
            metadata = document.get("metadata", {})
            source_type = metadata.get("source")
            if document.get("document_id") in selected_sources:
                filtered.append(document)
            elif (
                source_type == "pdf"
                and metadata.get("filename") in selected_sources
            ):
                filtered.append(document)
            elif (
                source_type == "youtube"
                and metadata.get("video_url") in selected_sources
            ):
                filtered.append(document)
        return filtered

    def generate_quiz(
        self,
        query: str,
        embedded_docs: Sequence[Dict[str, Any]],
        num_questions: int = 5,
        difficulty: str = "medium",
        sources: Optional[Iterable[str]] = None,
        index: Optional[Any] = None,
        *,
        selected_document_ids: Optional[Set[str]] = None,
        user_id: Optional[str] = None,
        retrieval_index: Optional[SessionRetrievalIndex] = None,
        bm25_index: Optional[BM25Index] = None,
    ) -> str:
        documents = self.filter_docs(embedded_docs, sources)
        if selected_document_ids is not None:
            owned_ids = {
                with_document_ids(document)["document_id"]
                for document in documents
            }
            if not selected_document_ids.issubset(owned_ids):
                raise PermissionError(
                    "Selected document IDs are not present in the provided collection."
                )
            documents = [
                with_document_ids(document)
                for document in documents
                if with_document_ids(document)["document_id"]
                in selected_document_ids
            ]
        if not documents:
            return "No documents available"

        rewrite_plan = QueryRewriter(
            client=self.client,
            model_name=self.model,
        ).rewrite(query, topic_mode=True)
        dense_queries = build_retrieval_queries(
            query,
            additional_queries=rewrite_plan.subqueries,
        )
        bm25_queries = build_retrieval_queries(
            query,
            additional_queries=[
                *rewrite_plan.expansion_terms,
                *rewrite_plan.subqueries,
            ],
        )
        ordered_bm25_queries = []
        seen_bm25_queries = set()
        for candidate in [
            bm25_queries[0],
            *rewrite_plan.expansion_terms,
            *bm25_queries[1:],
        ]:
            normalized = " ".join(candidate.split())
            key = normalized.casefold()
            if normalized and key not in seen_bm25_queries:
                ordered_bm25_queries.append(normalized)
                seen_bm25_queries.add(key)
        bm25_queries = ordered_bm25_queries
        config = HybridRetrievalConfig.from_env()
        top_k = max(config.final_top_k, num_questions * 2)

        if retrieval_index is not None:
            if user_id is None:
                raise ValueError("A session owner ID is required for quiz retrieval.")
            if selected_document_ids is None:
                selected_document_ids = {
                    with_document_ids(document)["document_id"]
                    for document in documents
                }
            retrieved = retrieve_relevant_chunks(
                query,
                selected_document_ids,
                user_id,
                top_k,
                retrieval_index=retrieval_index,
                dense_queries=dense_queries,
                bm25_queries=bm25_queries,
            )
        else:
            if index is None or len(documents) != len(embedded_docs):
                index = create_faiss_index(documents)
            dense_results = [
                retrieve_documents(
                    search_query,
                    index,
                    documents,
                    k=max(config.dense_top_k, num_questions * 2),
                )
                for search_query in dense_queries
            ]
            keyword_index = bm25_index or BM25Index(index_path=None)
            if bm25_index is None:
                keyword_index.sync_documents(documents)
            keyword_results = [
                keyword_index.retrieve(
                    search_query,
                    k=max(config.bm25_top_k, num_questions * 2),
                    document_ids={
                        document["document_id"] for document in documents
                    },
                )
                for search_query in bm25_queries
            ]
            retrieved = reciprocal_rank_fusion(
                [*dense_results, *keyword_results],
                top_k=top_k,
                rrf_k=config.rrf_k,
            )

        if not retrieved:
            return "No documents available"

        context = "\n\n".join(
            f"[Chunk ID: {document['chunk_id']}]\n{document['text'][:600]}"
            for document in retrieved
        )
        prompt_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "prompts",
            "quiz_prompt.txt",
        )
        with open(prompt_path, "r", encoding="utf-8") as prompt_file:
            template = prompt_file.read()

        prompt = template.format(
            num_questions=num_questions,
            difficulty_instruction=self.get_difficulty(difficulty),
            context=context,
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"temperature": 0.3},
            )
        except Exception as error:
            return f"Error: {str(error)}"

        return _deduplicate_quiz_questions(
            response.text or "",
            max_questions=num_questions,
        )
