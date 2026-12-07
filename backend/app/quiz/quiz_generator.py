import os
import re
import secrets
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Sequence

from google import genai

from rag.query_rewriting import QueryRewriter
from vectorstore.retrieval_config import HybridRetrievalConfig
from vectorstore.retrieval_service import (
    SessionRetrievalIndex,
    document_ids_for_sources,
    retrieve_relevant_chunks,
)


_QUESTION_HEADER = re.compile(r"(?im)^\s*Question\s+\d+\s*:\s*$")
_SOURCE_CHUNK = re.compile(
    r"^\s*Source\s+chunk(?:\s+ID)?\s*:\s*(\S+)\s*$",
    flags=re.IGNORECASE,
)
_OPTION_OR_ANSWER = re.compile(r"^\s*(?:[A-D]\)|Answer\s*:)", flags=re.IGNORECASE)


def build_retrieval_queries(
    topic: str, additional_queries: Optional[Sequence[str]] = None
) -> List[str]:
    """Create distinct search queries to cover broad quiz topics."""
    primary = topic.strip()
    if not primary:
        return []

    parts = [
        part.strip()
        for part in re.split(r"[,;\n]|\s+\band\b\s+", primary, flags=re.IGNORECASE)
        if part.strip()
    ]
    if len(parts) > 1:
        candidates = [primary] + parts
    elif primary.casefold() in {"operating system", "operating systems", "os"}:
        candidates = [
            primary,
            "Operating system fundamentals, processes, and CPU scheduling",
            "Operating system memory management and virtual memory",
            "Operating system file systems, synchronization, and deadlocks",
        ]
    else:
        candidates = [
            primary,
            f"{primary} key concepts",
            f"{primary} applications and examples",
        ]
    candidates.extend(additional_queries or [])

    unique_queries = []
    seen = set()
    for candidate in candidates:
        normalized = " ".join(candidate.split())
        key = normalized.casefold()
        if normalized and key not in seen:
            seen.add(key)
            unique_queries.append(normalized)
    return unique_queries[:6]


def _deduplicate_quiz_questions(quiz_text: str, max_questions: int) -> str:
    """Drop repeated source chunks and near-duplicate question wording."""
    headers = list(_QUESTION_HEADER.finditer(quiz_text))
    if not headers:
        return quiz_text.strip()

    seen_chunks = set()
    seen_question_texts = []
    unique_blocks = []
    for position, header in enumerate(headers):
        end = headers[position + 1].start() if position + 1 < len(headers) else len(quiz_text)
        lines = quiz_text[header.end():end].strip().splitlines()
        source_chunk_id = None
        cleaned_lines = []
        question_lines = []
        reading_question = True

        for line in lines:
            source_match = _SOURCE_CHUNK.match(line)
            if source_match:
                source_chunk_id = source_match.group(1)
                continue
            if _OPTION_OR_ANSWER.match(line):
                reading_question = False
            elif reading_question:
                question_lines.append(line.strip())
            cleaned_lines.append(line.rstrip())

        normalized_question = re.sub(
            r"[^a-z0-9]+", " ", " ".join(question_lines).casefold()
        ).strip()
        if not normalized_question:
            continue
        if source_chunk_id and source_chunk_id in seen_chunks:
            continue
        is_near_duplicate = any(
            len(normalized_question) >= 24
            and len(previous) >= 24
            and SequenceMatcher(None, normalized_question, previous).ratio() >= 0.9
            for previous in seen_question_texts
        )
        if is_near_duplicate:
            continue

        if source_chunk_id:
            seen_chunks.add(source_chunk_id)
        seen_question_texts.append(normalized_question)
        unique_blocks.append(
            f"Question {len(unique_blocks) + 1}:\n" + "\n".join(cleaned_lines).strip()
        )
        if len(unique_blocks) == max_questions:
            break

    return "\n\n".join(unique_blocks)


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

    def generate_quiz(
        self,
        query: str,
        embedded_docs: List[Dict[str, Any]],
        num_questions: int = 5,
        difficulty: str = "medium",
        sources: Optional[Iterable[str]] = None,
        selected_document_ids: Optional[Iterable[str]] = None,
        user_id: Optional[str] = None,
        retrieval_index: Optional[SessionRetrievalIndex] = None,
        retrieval_queries: Optional[Sequence[str]] = None,
    ) -> str:
        if retrieval_index is None:
            user_id = secrets.token_urlsafe(32)
            retrieval_index = SessionRetrievalIndex(user_id)
            retrieval_index.sync_documents(embedded_docs)
        elif user_id is None:
            raise ValueError("user_id is required with a session retrieval index")
        else:
            retrieval_index.authorize(user_id)
            retrieval_index.sync_documents(embedded_docs)

        if selected_document_ids is None:
            selected_document_ids = document_ids_for_sources(
                retrieval_index.documents, sources
            )
        elif sources is not None:
            selected_source_ids = document_ids_for_sources(
                retrieval_index.documents, sources
            )
            selected_document_ids = set(selected_document_ids).intersection(
                selected_source_ids
            )

        if not retrieval_index.documents:
            return "No documents available"

        query_rewriter = QueryRewriter(
            client=self.client,
            model_name=self.model,
        )
        rewrite_plan = query_rewriter.rewrite(query, topic_mode=True)
        fallback_queries = build_retrieval_queries(
            query, retrieval_queries
        )[1:]
        query_candidates = [
            *(retrieval_queries or []),
            *(rewrite_plan.subqueries or fallback_queries),
        ]
        topic_queries = []
        seen_topic_queries = {query.casefold()}
        for candidate in query_candidates:
            normalized = " ".join(candidate.split())
            key = normalized.casefold()
            if normalized and key not in seen_topic_queries:
                seen_topic_queries.add(key)
                topic_queries.append(normalized)
            if len(topic_queries) >= query_rewriter.config.max_subqueries:
                break

        config = HybridRetrievalConfig.from_env()
        retrieved = retrieve_relevant_chunks(
            query,
            selected_document_ids,
            user_id,
            top_k=max(config.final_top_k, num_questions * 2),
            retrieval_index=retrieval_index,
            dense_queries=[query] + topic_queries,
            bm25_queries=[query] + rewrite_plan.expansion_terms + topic_queries,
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
            return _deduplicate_quiz_questions(
                response.text.strip(), max_questions=num_questions
            )
        except Exception as error:
            return f"Error: {str(error)}"
