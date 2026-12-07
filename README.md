# 📚 LearnMate – AI-Powered Learning Assistant

> Learn from videos and PDFs, ask questions with sources, and test yourself with adaptive quizzes.

LearnMate is an AI-based learning system that integrates content from multiple YouTube videos and PDF documents into a single interactive platform. Using Retrieval-Augmented Generation (RAG), it enables users to ask questions, receive accurate answers with source references, and generate adaptive quizzes for effective self-assessment.

---

## 🚀 Features

### 📺 Multi-Source Learning

* Add multiple YouTube video links
* Upload multiple PDF documents
* Automatically extracts and processes content

### ❓ Question Answering (RAG)

* Ask questions from uploaded content
* Get accurate, context-aware answers
* Includes source references:

  * 📍 YouTube timestamps
  * 📄 PDF page numbers

### 🧠 Adaptive Quiz Generation

* Generate quizzes based on:

  * Number of questions
  * Difficulty level
  * Topics
  * Selected sources
* Instant scoring with percentage-based evaluation

---

## ⚙️ Tech Stack

* **Frontend:** Streamlit
* **Backend:** Python
* **LLM:** Gemini (for answer generation and quiz creation)
* **Vector Database:** FAISS
* **Embeddings:** all-MiniLM-L6-v2
* **Persistent storage:** Private Supabase Storage, scoped per browser visitor
* **Data Processing:**

  * YouTube Transcript API
  * PyMuPDF (fitz) for PDF text extraction

---

## ▶️ How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/learnmate.git
cd learnmate
```

### 2. Create the project environment and install requirements

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use the same virtual-environment interpreter to install dependencies and start
the app. This prevents packages installed for a different Python interpreter
from causing `ModuleNotFoundError` errors.

### 3. Run the App

```powershell
Set-Location backend
..\.venv\Scripts\python.exe -m streamlit run app\main.py
```

---

## 🔐 Environment Variables

Create a `.env` file in the repository root (or configure Streamlit secrets) with:

```env
GOOGLE_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
MAX_CONTEXT_LENGTH=2000
DENSE_TOP_K=10
BM25_TOP_K=10
FINAL_TOP_K=5
RRF_K=60
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your_server_only_service_role_key
SUPABASE_STORAGE_BUCKET=learnmate-private
VISITOR_TOKEN_SECRET=replace_with_a_random_secret_at_least_32_bytes
```

Generate `VISITOR_TOKEN_SECRET` with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Set Python 3.12 in Streamlit Community Cloud's app settings to match local
validation and the scheduled cleanup workflow. The root `requirements.txt`
includes `backend/requirements.txt` so Cloud builds discover the runtime
dependencies.

### Streamlit Community Cloud deployment

1. Create a **private** Supabase Storage bucket named `learnmate-private`.
2. Deploy `backend/app/main.py` as the app's entrypoint and select Python 3.12.
   The upload-size setting is in the repository-root `.streamlit/config.toml`.
3. Add `GOOGLE_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and
   `VISITOR_TOKEN_SECRET` in the app's Streamlit secrets. Keep the service-role
   key server-side; never add it to frontend code or public configuration.
   `SUPABASE_STORAGE_BUCKET` is optional and defaults to `learnmate-private`.
4. For scheduled cleanup, add `SUPABASE_URL` and
   `SUPABASE_SERVICE_ROLE_KEY` as GitHub Actions repository secrets. Set
   `SUPABASE_STORAGE_BUCKET` there only if using a bucket name other than the
   default, then enable Actions for the repository.

Dense FAISS retrieval and BM25 keyword retrieval use the same visitor-selected
chunks. Their ranked results are combined with Reciprocal Rank Fusion. Retrieval
indexes are rebuilt in memory for each visitor/session and are not persisted to
the old shared local index paths. Existing `TOP_K` remains a compatibility
fallback for dense and final retrieval depth when the corresponding new setting
is not provided.

### Comparing retrieval methods

The evaluation helper compares FAISS-only, BM25-only, and hybrid RRF retrieval
against manually labeled query/chunk pairs. It reports macro Recall@5, Recall@10,
MRR, and mean retrieval latency in milliseconds; the result depends on the
provided evaluation set and does not imply that one method is better.

Run it from `backend/app` after loading the same embedded collection and FAISS
index used by the app:

```python
from vectorstore.evaluation import EvaluationCase, compare_retrieval_methods
from vectorstore.retrieval_config import HybridRetrievalConfig

cases = [
    EvaluationCase(
        query="How does gradient descent update weights?",
        relevant_chunk_ids={"chunk_id_from_embedded_docs"},
    ),
]
report = compare_retrieval_methods(
    cases,
    embedded_docs,
    faiss_index,
    config=HybridRetrievalConfig(),
)
print(report)
```

`compare_query_rewriting_methods` reports FAISS-only, BM25-only, hybrid baseline,
contextual, keyword-expansion, decomposition, and full-rewrite variants using
Recall@5, Recall@10, MRR, and retrieval latency. Supply prebuilt
`QueryRewritePlan` values (or use `build_query_rewrite_plans`) and the current
session retrieval index. An `answer_evaluator` callback can additionally report
answer correctness and citation precision/recall/F1 when cases include expected
citation chunk IDs. No labeled answer benchmark is bundled, so these metrics
should be interpreted only with an annotated evaluation set.


---

## 💡 Use Cases

* Learn from multiple videos in one place
* Ask doubts and get answers with references
* Revise concepts using generated quizzes
* Combine learning from PDFs and videos

---

## 📊 Example Outputs

### ✅ Answer with Source

```
Answer: Gradient descent is an optimization algorithm used to minimize loss...
Source: YouTube (02:30)
```

### 📝 Quiz Example

```
Q1. What is overfitting?
A. ...
B. ...
C. ...
D. ...

Score: 80%
```

---

## 🚧 Future Improvements

* Improved retrieval (hybrid search)
* UI enhancements
* Support for additional file formats
* Optional account authentication

---

## 👨‍💻 Authors

* [Karan Tekchandani](https://github.com/Karan3705)
* [Ayush Singhal](https://github.com/ayush-3107)
