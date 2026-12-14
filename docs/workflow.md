# ScholarSync AI — End-to-End Workflows

## 1. Document Ingestion & Indexing Workflow
1. User uploads one or more PDF files in **My Research Library** and selects a target project.
2. `DocumentService.ingest_pdf_bytes` validates PDF header (`%PDF-`), page count, encryption status, and size limit (`MAX_UPLOAD_MB`).
3. SHA-256 hash checks prevent duplicate document ingestion.
4. `PDFProcessor.extract` iterates through pages with PyMuPDF (`fitz`). Pages with low embedded text (< 60 chars) or embedded images with sparse text trigger `OCRProcessor` (Tesseract via `pytesseract`) at 200 DPI.
5. Extracted page texts are saved to `data/processed/doc_<id>_pages.json` for auditability and page-level citation verification.
6. `TextChunker` splits each page into ~1000-character chunks (200-character overlap), tagging every chunk with `document_id`, `document_name`, `project_id`, `page_number`, and `chunk_index`.
7. `EmbeddingManager` encodes chunks into normalized dense vectors using Sentence Transformers (`all-MiniLM-L6-v2`).
8. `VectorStore` upserts embeddings and metadata into persistent ChromaDB (`data/chroma_db/`), and `DatabaseManager` updates document status to `indexed`.

## 2. Grounded RAG Q&A & Verification Workflow
1. User selects project/document scope and Top-K in **AI Research Chat** and submits a question.
2. `SemanticRetriever` embeds the question and queries ChromaDB with cosine similarity and metadata filters.
3. `RAGPipeline` constructs a prompt containing recent conversation history, numbered source passages (`Document`, `Page`, `Chunk ID`, `Similarity`), and `STRICT_RAG_SYSTEM_PROMPT`.
4. `LLMService` calls the configured Gemini model.
5. `CitationManager` builds traceable citations and audits inline `[DocumentName, p. X]` references against retrieved chunks and saved page text.
6. `AnswerVerifier` evaluates claim-to-passage overlap, numeric consistency, and cross-paper differences, assigning `Supported`, `Partially Supported`, `Insufficient Evidence`, or `Conflicting Evidence`.
7. Messages, citations, and verification metadata are persisted to SQLite.

## 3. Analysis, Evaluation & Export Workflows
- **Paper Summarizer**: Detects academic headings (`Abstract` through `Future Work`) or uses sequential page-range fallback, then generates structured grounded JSON summaries.
- **Cross-Paper Comparison**: Extracts 9 standardized dimensions across 2+ papers, marks missing dimensions as `Not reported`, and exports CSV/PDF/DOCX.
- **Research Gap Finder**: Surfaces author-reported limitations, recurring methods/datasets, and potential underexplored areas strictly scoped to the analyzed collection.
- **RAG Evaluation**: Evaluates Precision@K, Recall@K, retrieval latency, faithfulness, citation accuracy, and answer relevance against manually verified QA datasets and logs runs in SQLite.
