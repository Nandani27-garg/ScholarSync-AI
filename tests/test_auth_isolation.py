"""Tests for multi-user authentication (PBKDF2 + SQLite) and strict per-user workspace isolation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from auth import AuthManager, hash_password, verify_password
from config import AppConfig, get_user_config
from core.rag_pipeline import RAGPipeline
from core.retrieval import SemanticRetriever
from core.vector_store import VectorStore
from database.db_manager import DatabaseManager
from services.chat_service import ChatService
from services.document_service import DocumentService
from tests.conftest import DeterministicTestEmbedder, MockLLMProvider, create_sample_pdf


def test_password_hashing_and_verification():
    h1 = hash_password("SecretPass123!")
    h2 = hash_password("SecretPass123!")

    assert h1.startswith("pbkdf2_sha256$")
    assert h1 != h2  # Random per-hash salt
    assert verify_password("SecretPass123!", h1) is True
    assert verify_password("WrongPass!", h1) is False
    assert verify_password("", h1) is False
    assert verify_password("SecretPass123!", "corrupted-hash") is False


def test_auth_manager_register_login_and_demo_guest(tmp_path: Path):
    auth = AuthManager(db_path=tmp_path / "users.db")

    # Validation checks
    bad_email = auth.register_user("Alice", "not-an-email", "password123")
    assert bad_email["success"] is False

    short_pw = auth.register_user("Alice", "alice@example.edu", "123")
    assert short_pw["success"] is False

    # Successful registration
    reg = auth.register_user("Alice Researcher", "Alice@Example.edu", "StrongPass99")
    assert reg["success"] is True
    assert reg["user"]["email"] == "alice@example.edu"
    assert reg["user"]["user_id"] >= 1
    assert reg["user"]["is_guest"] is False

    # Duplicate email prevented
    dup = auth.register_user("Alice Two", "alice@example.edu", "AnotherPass99")
    assert dup["success"] is False

    # Case-insensitive login & wrong password rejection
    ok_login = auth.authenticate_user("ALICE@example.edu", "StrongPass99")
    assert ok_login["success"] is True
    assert ok_login["user"]["user_id"] == reg["user"]["user_id"]

    bad_login = auth.authenticate_user("alice@example.edu", "WrongPassword")
    assert bad_login["success"] is False

    # Isolated Demo Guest accounts
    g1 = auth.create_demo_guest()
    g2 = auth.create_demo_guest()
    assert g1["success"] is True and g2["success"] is True
    assert g1["user"]["is_guest"] is True
    assert g1["user"]["user_id"] != g2["user"]["user_id"]
    assert g1["user"]["email"] != g2["user"]["email"]

    # Login rate-limiting lockout after 5 consecutive failures
    for _ in range(5):
        fail_res = auth.authenticate_user("alice@example.edu", "WrongPassword")
        assert fail_res["success"] is False
    locked_res = auth.authenticate_user("alice@example.edu", "StrongPass99")
    assert locked_res["success"] is False
    assert "too many failed login attempts" in locked_res["error"].lower()

    # Stale guest cleanup deletes expired guests & dirs while preserving registered users
    guest_dir = tmp_path / "data" / f"user_{g1['user']['user_id']}"
    guest_dir.mkdir(parents=True, exist_ok=True)
    with auth.connection() as conn:
        conn.execute(
            "UPDATE users SET created_at = '2020-01-01 00:00:00 UTC' WHERE id = ?",
            (g1["user"]["user_id"],),
        )
    removed = auth.cleanup_stale_guests(max_age_hours=24, data_dir=tmp_path / "data")
    assert removed == 1
    assert not guest_dir.exists()
    assert auth.get_user_by_id(reg["user"]["user_id"]) is not None


def test_per_user_data_and_vector_isolation(tmp_path: Path):
    auth = AuthManager(db_path=tmp_path / "users.db")
    u1 = auth.register_user("User Alpha", "alpha@lab.edu", "PassAlpha1")["user"]
    u2 = auth.register_user("User Beta", "beta@lab.edu", "PassBeta2")["user"]

    base_cfg = replace(
        AppConfig(),
        data_dir=tmp_path / "data",
        auth_db_path=tmp_path / "users.db",
    )
    cfg_a = get_user_config(u1["user_id"], base_config=base_cfg)
    cfg_b = get_user_config(u2["user_id"], base_config=base_cfg)

    assert cfg_a.uploads_dir.parent.name == f"user_{u1['user_id']}"
    assert cfg_b.uploads_dir.parent.name == f"user_{u2['user_id']}"
    assert cfg_a.db_path != cfg_b.db_path
    assert cfg_a.chroma_collection == f"scholarsync_user_{u1['user_id']}"
    assert cfg_b.chroma_collection == f"scholarsync_user_{u2['user_id']}"

    embedder = DeterministicTestEmbedder()

    db_a = DatabaseManager(cfg_a.db_path)
    vs_a = VectorStore(persist_dir=cfg_a.chroma_dir, collection_name=cfg_a.chroma_collection)
    doc_svc_a = DocumentService(db=db_a, config=cfg_a, embedding_manager=embedder, vector_store=vs_a)

    db_b = DatabaseManager(cfg_b.db_path)
    vs_b = VectorStore(persist_dir=cfg_b.chroma_dir, collection_name=cfg_b.chroma_collection)
    doc_svc_b = DocumentService(db=db_b, config=cfg_b, embedding_manager=embedder, vector_store=vs_b)

    # Create sample PDFs for User A and User B (including the same PDF file to ensure no hash collision)
    secret_pdf = create_sample_pdf(
        tmp_path / "alpha_secret.pdf",
        pages_text=[
            "Quantum Photonic Lattice 2025\nAbstract\nAlpha user exclusive photonics experiment with 97.4% fidelity."
        ],
    )
    shared_pdf = create_sample_pdf(
        tmp_path / "shared_topic.pdf",
        pages_text=["Common Literature Review\nAbstract\nOverview of transformer attention mechanisms."],
    )

    proj_a = db_a.create_project("Alpha Private Project", "Confidential notes")
    res_a1 = doc_svc_a.ingest_pdf_bytes("alpha_secret.pdf", secret_pdf.read_bytes(), project_id=proj_a)
    res_a2 = doc_svc_a.ingest_pdf_bytes("shared_topic.pdf", shared_pdf.read_bytes(), project_id=proj_a)
    assert res_a1["status"] == "indexed"
    assert res_a2["status"] == "indexed"

    # User B can upload the exact same shared_topic.pdf without duplicate rejection against User A
    res_b = doc_svc_b.ingest_pdf_bytes("shared_topic.pdf", shared_pdf.read_bytes())
    assert res_b["status"] == "indexed"

    # User A creates chat, bookmark, saved passage, and evaluation dataset
    llm = MockLLMProvider(lambda p, s: "Alpha fidelity is 97.4% [alpha_secret.pdf, p. 1].")
    rag_a = RAGPipeline(retriever=SemanticRetriever(embedder, vs_a), llm_service=llm, db=db_a)
    rag_b = RAGPipeline(retriever=SemanticRetriever(embedder, vs_b), llm_service=llm, db=db_b)

    chat_a = ChatService(db=db_a, rag_pipeline=rag_a)
    sess_a = db_a.create_chat_session("Alpha Session", project_id=proj_a)
    chat_a.send_message(sess_a, "What is the fidelity in Quantum Photonic Lattice?", top_k=3)
    db_a.add_bookmark(answer="Alpha A", question="Alpha Q", project_id=proj_a)
    db_a.add_saved_passage(
        document_id=res_a1["document_id"],
        document_name="alpha_secret.pdf",
        page_number=1,
        passage_text="Alpha exclusive passage",
        project_id=proj_a,
    )
    db_a.create_evaluation_dataset("Alpha Eval", [{"question": "Q", "expected_docs": ["alpha_secret.pdf"]}])

    # Verify strict isolation: User B cannot see ANY of User A's data or vectors
    assert [d["original_filename"] for d in db_b.list_documents()] == ["shared_topic.pdf"]
    assert all(p["name"] != "Alpha Private Project" for p in db_b.list_projects())
    assert db_b.list_chat_sessions() == []
    assert db_b.list_bookmarks() == []
    assert db_b.list_saved_passages() == []
    assert db_b.list_evaluation_datasets() == []

    # Verify User B's vector retrieval never leaks User A's secret document
    b_res = SemanticRetriever(embedder, vs_b).retrieve("Quantum Photonic Lattice 97.4% fidelity", top_k=5)
    assert all(hit.document_name != "alpha_secret.pdf" for hit in b_res.chunks)
    assert all("97.4%" not in hit.text for hit in b_res.chunks)

    # Verify User B's RAG pipeline only sees User B's collection
    b_rag_ans = rag_b.ask("What is the fidelity in Quantum Photonic Lattice?", top_k=5)
    assert all(c.document_name != "alpha_secret.pdf" for c in b_rag_ans.citations)
    assert any(c.document_name == "alpha_secret.pdf" for c in rag_a.ask("Quantum Photonic Lattice", top_k=3).citations)
