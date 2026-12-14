# ScholarSync AI Architecture

## 1. Layered Design
ScholarSync AI follows a clean 4-layer architecture separating presentation, orchestration, core AI/RAG engines, and persistence:

1. **Presentation Layer (`app.py`, `components/`, `pages/`)**
   - `app.py` initializes shared resources (`DatabaseManager`, `EmbeddingManager`, `VectorStore`, `OCRProcessor`) via `@st.cache_resource` and routes between 10 specialized pages.
   - `components/` provides reusable Dark/Light CSS themes (`styles.py`), metric/feature cards (`cards.py`), citation & verification expanders (`citations.py`), Plotly evaluation charts (`charts.py`), and sidebar navigation (`sidebar.py`).

2. **Service Layer (`services/`)**
   - `document_service.py`: Validates uploaded PDFs, computes SHA-256 hashes for deduplication, executes extraction/OCR, chunking, embedding, and vector indexing, and handles deletion/reprocessing across SQLite, ChromaDB, and disk.
   - `llm_service.py`: Modular LLM abstraction (`BaseLLMProvider`) with `GeminiProvider` as primary backend and sanitized error handling (missing key, invalid key, rate limit, timeout).
   - `chat_service.py`: Manages multi-turn sessions, SQLite history persistence, bookmarks, and saved passages.
   - `report_service.py` & `export_service.py`: Assembles structured reports and renders PDF (ReportLab), DOCX (`python-docx`), and CSV (`pandas`) downloads.

3. **Core AI & Processing Layer (`core/`)**
   - `pdf_processor.py` & `ocr_processor.py`: Page-by-page PyMuPDF extraction with automatic Tesseract OCR fallback on image/low-text pages and JSON page cache (`data/processed/`).
   - `text_chunker.py`: Recursive character splitting (default 1000 chars, 200 overlap) preserving `document_id`, `document_name`, `project_id`, `page_number`, and `chunk_id`.
   - `embedding_manager.py` & `vector_store.py`: Sentence-Transformer normalized embeddings (`all-MiniLM-L6-v2`) persisted in ChromaDB using cosine similarity (`hnsw:space: cosine`).
   - `retrieval.py` & `rag_pipeline.py`: Semantic Top-K retrieval with project/document filters, strict system prompt grounding, and citation/verification post-processing.
   - `citation_manager.py` & `answer_verifier.py`: Audits inline citations against retrieved chunks and extracted page text, flags unsupported numeric/factual claims, and detects potential inter-paper conflicts.
   - `summarizer.py`, `comparison_engine.py`, `research_gap_engine.py`, `evaluation_engine.py`: Grounded academic analysis and quantitative RAG evaluation.

4. **Persistence Layer (`database/`)**
   - `db_manager.py` & `models.py`: SQLite relational schema (`research_projects`, `documents`, `document_metadata`, `chat_sessions`, `chat_messages`, `bookmarks`, `saved_passages`, `evaluation_datasets`, `evaluation_runs`, `user_settings`, `activity_logs`) with foreign keys and indexes.
