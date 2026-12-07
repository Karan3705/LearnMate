import os
from google import genai

# vector retrieval (reuse same pipeline idea)
from vectorstore.retrieval import retrieve_documents
from vectorstore.vectordb import create_faiss_index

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

    # -------------------------
    # Filter Sources
    # -------------------------
    def filter_docs(self, docs, sources):

        if sources is None:
            return docs

        selected_sources = set(sources)
        filtered = []
        for d in docs:
            metadata = d.get("metadata", {})
            source_type = metadata.get("source")
            if d.get("document_id") in selected_sources:
                filtered.append(d)
            elif source_type == "pdf" and metadata.get("filename") in selected_sources:
                filtered.append(d)
            elif source_type == "youtube" and metadata.get("video_url") in selected_sources:
                filtered.append(d)
        return filtered

    # -------------------------
    # Generate Quiz
    # -------------------------
    def generate_quiz(
        self,
        query,
        embedded_docs,
        num_questions=5,
        difficulty="medium",
        sources=None,
        index=None,
    ):

        # Step 1: Filter docs
        docs = self.filter_docs(embedded_docs, sources)

        if not retrieval_index.documents:
            return "No documents available"
        if index is None:
            index = create_faiss_index(docs)

        # -------------------------
        # Step 3: Retrieve
        # -------------------------

        retrieved = retrieve_documents(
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
