import sys
import json
import time
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"

sys.path.insert(0, str(ROOT / "src"))


st.set_page_config(
    page_title="Hybrid Search & Evaluation Engine",
    page_icon="🔎",
    layout="wide"
)


METHODS = [
    "BM25",
    "Dense",
    "Hybrid",
    "Hybrid + Reranking"
]


@st.cache_resource
def load_pipeline():

    from rag_pipeline import RAGPipeline

    return RAGPipeline()


def load_json(filename):

    with open(DATA / filename, encoding="utf-8") as file:
        return json.load(file)



def comparison_chart(frame):

    palette = [
        "#5C3522",
        "#A47148",
        "#80613E",
        "#C8A47E",
        "#A35D50"
    ]

    metrics = list(frame.columns)

    data = frame.rename_axis("Method").reset_index().melt(
        id_vars="Method",
        var_name="Metric",
        value_name="Value"
    )

    if metrics == ["mrr_at_10"]:
        domain = [0, 1]
        axis_title = "MRR"

    elif any(
        word in metric.lower()
        for metric in metrics
        for word in ["latency", "average", "p95"]
    ):
        domain = None
        axis_title = "Latency (ms)"

    else:
        domain = [0, 100]
        axis_title = "Percentage (%)"


    scale = (
        alt.Scale(domain=domain, zero=True)
        if domain is not None
        else alt.Scale(zero=True)
    )

    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X(
            "Value:Q",
            title=axis_title,
            scale=scale
        ),
        y=alt.Y(
            "Method:N",
            sort=METHODS,
            title=None
        ),
        yOffset=alt.YOffset("Metric:N", sort=metrics),
        color=alt.Color(
            "Metric:N",
            scale=alt.Scale(
                domain=metrics,
                range=palette[:len(metrics)]
            ),
            legend=alt.Legend(
                orient="top",
                title=None
            ) if len(metrics) > 1 else None
        ),
        tooltip=[
            "Method:N",
            "Metric:N",
            alt.Tooltip("Value:Q", format=".3f")
        ]
    ).properties(
        height=max(180, len(frame) * len(metrics) * 23)
    )

    st.altair_chart(chart)

    if frame.notna().all().all() and frame.eq(0).all().all():
        st.caption("All reported values are zero.")


st.title("Hybrid Search & Evaluation Engine")

st.caption(
    "Technical documentation search, "
    "grounded question answering and retrieval benchmarking"
)

search_tab, benchmark_tab = st.tabs([
    "Search & Chat",
    "Benchmark Dashboard"
])


# ==========================================
# TAB 1: SEARCH AND CHAT
# ==========================================

with search_tab:

    with st.form("search_form"):

        question = st.text_area(
            "Ask a question about Python",
            placeholder="How does multiple inheritance work?"
        )

        col1, col2 = st.columns(2)

        with col1:

            method = st.selectbox(
                "Retrieval method",
                METHODS
            )

        with col2:

            mode = st.radio(
                "Mode",
                ["Generate answer", "Retrieve only"]
            )

        submitted = st.form_submit_button(
            "Search",
            type="primary"
        )

    if submitted:

        st.session_state.pop("last_search", None)

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Processing your query..."):

                    pipeline = load_pipeline()

                    if mode == "Generate answer":

                        response, results = (
                            pipeline.answer_with_context(
                                question,
                                top_k=3,
                                method=method
                            )
                        )

                        response_data = response.model_dump(
                            mode="json"
                        )

                        latency = response_data[
                            "retrieval_latency_ms"
                        ]

                    else:

                        start = time.perf_counter()

                        results = pipeline.retrieve(
                            question,
                            method,
                            top_k=3
                        )

                        latency = (
                            time.perf_counter() - start
                        ) * 1000

                        response_data = None

                    st.session_state["last_search"] = {
                        "question": question,
                        "method": method,
                        "response": response_data,
                        "results": results,
                        "retrieval_latency_ms": latency
                    }

            except Exception as error:

                st.error(
                    f"Request failed: {type(error).__name__}. "
                    "Please check your connection and try again."
                )

    if "last_search" in st.session_state:

        result = st.session_state["last_search"]
        response = result["response"]

        st.subheader(result["question"])
        st.caption(f"Method: {result['method']}")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieved chunks",
            len(result["results"])
        )

        col2.metric(
            "Retrieval latency",
            f"{result['retrieval_latency_ms']:.2f} ms"
        )

        if response:

            col3.metric(
                "Total response time",
                f"{response['total_latency_ms'] / 1000:.2f} s"
            )

            st.subheader("Generated answer")

            if response["answer_found"]:

                st.success(response["answer"])

            else:

                st.warning(response["answer"])

            st.caption(f"Model: {response['model']}")

            st.subheader("Citations")

            for citation in response["citations"]:

                st.write(
                    f"**{citation['filename']}** — "
                    f"`{citation['chunk_id']}`"
                )

            if not response["citations"]:
                st.caption("No citations returned.")

        cited_ids = {
            citation["chunk_id"]
            for citation in response["citations"]
        } if response else set()

        st.subheader("Retrieved document chunks")

        for rank, chunk in enumerate(
            result["results"],
            start=1
        ):

            cited = (
                " | Cited"
                if chunk["chunk_id"] in cited_ids
                else ""
            )

            with st.expander(
                f"{rank}. {chunk['filename']} | "
                f"{chunk['chunk_id']}{cited}"
            ):

                score = chunk.get("score")

                if score is not None:
                    st.caption(f"Retrieval score: {score:.4f}")

                st.code(
                    chunk["text"],
                    language=None
                )


# ==========================================
# TAB 2: BENCHMARK DASHBOARD
# ==========================================

with benchmark_tab:

    try:

        retrieval = load_json(
            "unified_evaluation.json"
        )

        rag = load_json(
            "rag_evaluation.json"
        )

        retrieval_df = pd.DataFrame(
            retrieval["summary"]
        )

        rag_df = pd.DataFrame(
            rag["summary"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Benchmark questions",
            retrieval["total_benchmark_questions"]
        )

        col2.metric(
            "Retrieval methods",
            len(retrieval_df)
        )

        col3.metric(
            "RAG evaluations",
            f"{rag['completed_evaluations']}/"
            f"{rag['expected_evaluations']}"
        )

        if not rag["complete"]:
            st.warning("RAG benchmark is incomplete.")

        st.header("Retrieval performance")

        retrieval_chart = retrieval_df.set_index(
            "method"
        )

        recall_columns = [
            "hit_rate_at_3",
            "recall_at_3",
            "recall_at_10"
        ]

        recall_chart = (
            retrieval_chart[recall_columns] * 100
        ).rename(columns={
            "hit_rate_at_3": "Hit Rate@3",
            "recall_at_3": "Recall@3",
            "recall_at_10": "Recall@10"
        })

        st.subheader("Retrieval quality (%)")

        comparison_chart(recall_chart)

        st.subheader("Mean reciprocal rank")

        comparison_chart(
            retrieval_chart[["mrr_at_10"]]
        )

        st.subheader("Retrieval latency (ms)")

        comparison_chart(
            retrieval_chart[[
                "average_latency_ms",
                "p95_latency_ms"
            ]].rename(columns={
                "average_latency_ms": "Average",
                "p95_latency_ms": "P95"
            })
        )

        st.dataframe(
            retrieval_df.round(4),
            hide_index=True
        )

        st.caption(
            "Retrieval metrics use the 26 answerable "
            "benchmark questions."
        )

        st.divider()

        st.header("RAG answer quality")

        quality_columns = [
            "faithfulness",
            "answer_correctness",
            "answerable_coverage",
            "abstention_accuracy",
            "citation_validity"
        ]

        quality_chart = (
            rag_df.set_index("method")[quality_columns]
            * 100
        ).rename(columns={
            "faithfulness": "Faithfulness",
            "answer_correctness": "Correctness",
            "answerable_coverage": "Coverage",
            "abstention_accuracy": "Abstention accuracy",
            "citation_validity": "Citation validity"
        })

        st.subheader("Answer quality (%)")

        comparison_chart(quality_chart)

        st.subheader("Unsupported claim ratio (%)")

        comparison_chart(
            rag_df.set_index("method")[
                ["hallucination_ratio"]
            ] * 100
        )

        st.subheader("End-to-end response latency (ms)")

        comparison_chart(
            rag_df.set_index("method")[
                ["average_latency_ms"]
            ]
        )

        st.dataframe(
            rag_df.round(4),
            hide_index=True
        )

        st.info(
            "Faithfulness is measured only for "
            "claim-bearing answers. Scores are generated "
            "by an LLM judge and are not independent "
            "human assessments. RAG latency may include "
            "API throttling and retry delays."
        )

    except FileNotFoundError:

        st.warning(
            "Benchmark results are missing. "
            "Run the evaluation scripts first."
        )