"""Module 12: RAG Evaluation Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from components.charts import build_latency_chart, build_metrics_bar_chart, build_runs_trend_chart
from config import get_config
from core.evaluation_engine import RAGEvaluationEngine


def _render_training_metrics_section(outputs_dir: Path) -> None:
    st.divider()
    st.subheader("Local LoRA Fine-Tuning & Benchmark Results")
    metrics_file = outputs_dir / "training_metrics.json"
    curve_file = outputs_dir / "loss_curve.png"
    bench_file = outputs_dir / "base_vs_lora_eval.json"

    if not metrics_file.exists() and not curve_file.exists():
        st.info(
            "No local LoRA fine-tuning artifacts found yet. Run `python -m training.train` "
            "to train the PEFT adapter and generate `training/outputs/loss_curve.png`."
        )
        return

    if metrics_file.exists():
        try:
            meta = json.loads(metrics_file.read_text(encoding="utf-8"))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Base Model", str(meta.get("base_model", "N/A")).split("/")[-1])
            m2.metric("Hardware Mode", str(meta.get("hardware_mode", "N/A")).split("(")[0].strip())
            init_l = meta.get("initial_train_loss")
            fin_l = meta.get("final_train_loss")
            m3.metric(
                "Final Train Loss",
                f"{fin_l:.4f}" if isinstance(fin_l, (int, float)) else "N/A",
                delta=(f"{fin_l - init_l:+.4f}" if isinstance(init_l, (int, float)) and isinstance(fin_l, (int, float)) else None),
                delta_color="inverse",
            )
            ev_l = meta.get("final_eval_loss")
            m4.metric("Validation Loss", f"{ev_l:.4f}" if isinstance(ev_l, (int, float)) else "N/A")
            st.caption(
                f"LoRA Rank r={meta.get('lora_r')} | Examples: {meta.get('train_examples')} train / "
                f"{meta.get('eval_examples')} val | Steps: {meta.get('global_steps')} | "
                f"Duration: {meta.get('duration_seconds')}s | Completed: {meta.get('completed_at')}"
            )
        except Exception as exc:
            st.warning(f"Could not parse training_metrics.json: {exc}")

    if curve_file.exists():
        st.image(str(curve_file), caption="Training & Validation Loss Curve (PEFT LoRA)", use_container_width=True)

    if bench_file.exists():
        try:
            bench = json.loads(bench_file.read_text(encoding="utf-8"))
            base_m = bench.get("base_model_metrics", {})
            lora_m = bench.get("fine_tuned_lora_metrics", {})
            st.markdown("#### Base Model vs. Fine-Tuned LoRA Adapter Evaluation")
            comp_df = pd.DataFrame(
                [
                    {
                        "Metric": "Answer Relevance (Token F1)",
                        "Base Model": base_m.get("avg_answer_relevance"),
                        "Fine-Tuned LoRA": lora_m.get("avg_answer_relevance"),
                    },
                    {
                        "Metric": "Context Relevance",
                        "Base Model": base_m.get("avg_context_relevance"),
                        "Fine-Tuned LoRA": lora_m.get("avg_context_relevance"),
                    },
                    {
                        "Metric": "Citation Correctness",
                        "Base Model": base_m.get("avg_citation_correctness"),
                        "Fine-Tuned LoRA": lora_m.get("avg_citation_correctness"),
                    },
                    {
                        "Metric": "Hallucination Rate (Lower Better)",
                        "Base Model": base_m.get("avg_hallucination_rate"),
                        "Fine-Tuned LoRA": lora_m.get("avg_hallucination_rate"),
                    },
                ]
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.warning(f"Could not parse base_vs_lora_eval.json: {exc}")


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    retriever = ctx["retriever"]
    rag_pipeline = ctx["rag_pipeline"]
    llm_service = ctx["llm_service"]
    active_project_id = ctx["active_project_id"]
    cfg = ctx.get("config") or get_config()

    st.header("RAG Evaluation Dashboard")
    st.caption(
        "Evaluate retrieval quality (Precision@K, Recall@K, latency) and answer quality "
        "(Faithfulness, Citation Accuracy, Answer Relevance) against a manually verified QA dataset."
    )

    with st.expander("Metric Definitions & Formulas", expanded=False):
        st.markdown(
            """
            - **Precision@K**: `relevant_chunks_in_top_K / K` (proportion of retrieved chunks matching expected document/page/keyword).
            - **Recall@K**: `unique_expected_targets_retrieved / total_expected_targets` (coverage of expected source documents/pages).
            - **Retrieval Latency (ms)**: Wall-clock time for query embedding + ChromaDB cosine search.
            - **Answer Faithfulness**: Uses human-reviewed label (`0.0–1.0`) when supplied, or `verified_claims / total_claims` from the Evidence Verification Layer.
            - **Citation Accuracy**: `valid_retrieved_citations / total_citations_in_answer`.
            - **Answer Relevance**: Token F1 overlap between the generated answer and the manually verified reference answer (when provided).
            """
        )

    datasets = db.list_evaluation_datasets()

    # Create dataset section
    with st.expander("Create or Import Evaluation Dataset", expanded=(len(datasets) == 0)):
        if len(datasets) == 0:
            st.info(
                "No evaluation dataset exists yet. Create one below using your uploaded PDFs so we "
                "can compute real, verifiable evaluation metrics (never fabricated percentages)."
            )
        ds_name = st.text_input("Dataset Name", placeholder="e.g., Major Project Benchmark v1")
        template_json = json.dumps(RAGEvaluationEngine.template_items(), indent=2)
        st.download_button(
            "Download JSON Dataset Template",
            data=template_json,
            file_name="evaluation_template.json",
            mime="application/json",
        )
        uploaded_json = st.file_uploader("Upload JSON Evaluation Dataset (optional)", type=["json"])
        if st.button("Create Dataset", type="primary"):
            if not ds_name.strip():
                st.error("Provide a dataset name.")
            else:
                items = []
                if uploaded_json:
                    try:
                        parsed = json.loads(uploaded_json.getvalue().decode("utf-8"))
                        if isinstance(parsed, list):
                            items = parsed
                        else:
                            st.error("Uploaded JSON must be a list of QA objects.")
                            return
                    except Exception as exc:
                        st.error(f"Invalid JSON: {exc}")
                        return
                db.create_evaluation_dataset(name=ds_name, items=items, project_id=active_project_id)
                st.success(f"Created dataset '{ds_name}'.")
                st.rerun()

    datasets = db.list_evaluation_datasets()
    if not datasets:
        _render_training_metrics_section(cfg.training_outputs_dir)
        return

    ds_map = {f"#{d['id']} — {d['name']} ({len(d['items'])} items)": d for d in datasets}
    sel_ds_label = st.selectbox("Active Evaluation Dataset", options=list(ds_map.keys()))
    active_ds = ds_map[sel_ds_label]
    items = list(active_ds.get("items") or [])

    # Add QA item form
    indexed_docs = db.list_documents(project_id=active_project_id, status="indexed")
    doc_names = [d["original_filename"] for d in indexed_docs]

    with st.expander("Add Verified QA Test Item", expanded=(len(items) == 0)):
        with st.form("add_eval_item_form", clear_on_submit=True):
            q_txt = st.text_input("Question", placeholder="What dataset did the authors use to evaluate the model?")
            exp_docs = st.multiselect("Expected Relevant Document(s)", options=doc_names)
            exp_pages_str = st.text_input("Expected Page Numbers (comma-separated, optional)", placeholder="e.g., 3, 4")
            exp_kw_str = st.text_input("Expected Keywords (comma-separated, optional)", placeholder="e.g., ImageNet, accuracy")
            ref_ans = st.text_area("Reference Ground-Truth Answer (optional)", height=80)
            human_faith = st.text_input("Optional Human Faithfulness Label (0.0 to 1.0)", placeholder="Leave blank for automated verification score")

            if st.form_submit_button("Add Test Question", type="primary"):
                if not q_txt.strip() or not exp_docs:
                    st.error("Question and at least one expected document are required.")
                else:
                    pages_list = []
                    for p in exp_pages_str.split(","):
                        if p.strip().isdigit():
                            pages_list.append(int(p.strip()))
                    kw_list = [k.strip() for k in exp_kw_str.split(",") if k.strip()]
                    faith_val = None
                    if human_faith.strip():
                        try:
                            faith_val = max(0.0, min(1.0, float(human_faith.strip())))
                        except ValueError:
                            st.error("Human faithfulness label must be a decimal between 0.0 and 1.0.")
                            return
                    items.append(
                        {
                            "question": q_txt.strip(),
                            "expected_documents": exp_docs,
                            "expected_pages": pages_list,
                            "expected_keywords": kw_list,
                            "reference_answer": ref_ans.strip(),
                            "human_faithfulness_label": faith_val,
                        }
                    )
                    db.update_evaluation_dataset(active_ds["id"], items)
                    st.success("Added QA item to dataset.")
                    st.rerun()

    if items:
        st.subheader(f"Dataset Items ({len(items)})")
        preview_df = pd.DataFrame(
            [
                {
                    "Question": it.get("question", ""),
                    "Expected Docs": ", ".join(it.get("expected_documents") or []),
                    "Expected Pages": ", ".join(str(p) for p in (it.get("expected_pages") or [])),
                    "Keywords": ", ".join(it.get("expected_keywords") or []),
                }
                for it in items
            ]
        )
        st.dataframe(preview_df, use_container_width=True, hide_index=True)

        rc1, rc2, rc3 = st.columns([1, 1.4, 1])
        with rc1:
            eval_k = st.slider("Evaluation Top-K", min_value=1, max_value=15, value=5)
        with rc2:
            eval_answers = st.checkbox(
                "Also evaluate LLM Answers (Faithfulness, Citation Accuracy, Relevance)",
                value=llm_service.is_configured(),
                disabled=not llm_service.is_configured(),
            )
        with rc3:
            if st.button("Delete Dataset", type="secondary"):
                db.delete_evaluation_dataset(active_ds["id"])
                st.rerun()

        if st.button("Run RAG Evaluation", type="primary"):
            if not indexed_docs:
                st.error("Upload and index papers before running evaluation.")
            else:
                engine = RAGEvaluationEngine(retriever=retriever, rag_pipeline=rag_pipeline)
                with st.spinner("Running evaluation across dataset items..."):
                    run_res = engine.evaluate(
                        items=items,
                        top_k=eval_k,
                        evaluate_answers=eval_answers,
                        document_ids=[d["id"] for d in indexed_docs],
                    )
                db.save_evaluation_run(
                    dataset_id=active_ds["id"],
                    top_k=run_res.top_k,
                    precision_at_k=run_res.precision_at_k,
                    recall_at_k=run_res.recall_at_k,
                    avg_retrieval_ms=run_res.avg_retrieval_ms,
                    faithfulness_score=run_res.faithfulness_score,
                    citation_accuracy=run_res.citation_accuracy,
                    answer_relevance=run_res.answer_relevance,
                    details={
                        "items": run_res.item_results,
                        "notes": run_res.methodology_notes,
                    },
                )
                st.success("Evaluation run completed and saved!")
                st.rerun()

    # Display Evaluation Runs
    runs = db.list_evaluation_runs(dataset_id=active_ds["id"])
    if runs:
        st.divider()
        latest = runs[0]
        st.subheader(f"Latest Evaluation Run (#{latest['id']} · {latest['created_at']})")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision@K", f"{latest['precision_at_k']:.2%}")
        c2.metric("Recall@K", f"{latest['recall_at_k']:.2%}")
        c3.metric("Avg Retrieval Time", f"{latest['avg_retrieval_ms']:.1f} ms")
        c4.metric(
            "Citation Accuracy",
            f"{latest['citation_accuracy']:.2%}" if latest.get("citation_accuracy") is not None else "N/A",
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(build_metrics_bar_chart(latest), use_container_width=True)
        with ch2:
            item_rows = (latest.get("details") or {}).get("items") or []
            if item_rows:
                st.plotly_chart(build_latency_chart(item_rows), use_container_width=True)

        if len(runs) > 1:
            st.plotly_chart(build_runs_trend_chart(runs), use_container_width=True)

        if item_rows:
            st.subheader("Per-Question Evaluation Breakdown")
            st.dataframe(pd.DataFrame(item_rows), use_container_width=True, hide_index=True)

    _render_training_metrics_section(cfg.training_outputs_dir)
