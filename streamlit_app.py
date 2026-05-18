import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from pipelines.workflow import run_clustering
from evaluation.cluster_interpretation import (
    get_top_terms_per_cluster,
    get_cluster_statistics,
    get_cluster_examples
)

st.set_page_config(
    page_title="Document Clustering System",
    layout="wide"
)

st.title("📄 Document Clustering System")
st.markdown("Interactive Unsupervised Document Clustering Dashboard")

# =========================
# Sidebar Configuration
# =========================

st.sidebar.header("⚙️ Configuration")

dataset = st.sidebar.selectbox(
    "Dataset",
    ["news", "wiki"]
)

features = st.sidebar.selectbox(
    "Feature Extraction",
    ["tfidf", "sentence_embedding"]
)

algorithm = st.sidebar.selectbox(
    "Clustering Algorithm",
    ["kmeans", "hierarchical", "gaussian_mixture"]
)

n_clusters = st.sidebar.slider(
    "Number of Clusters",
    min_value=2,
    max_value=50,
    value=20
)

max_samples = st.sidebar.slider(
    "Maximum Samples",
    min_value=100,
    max_value=5000,
    value=1000,
    step=100
)

save_plots = st.sidebar.checkbox(
    "Save Plots",
    value=False
)

run_button = st.sidebar.button("🚀 Run Clustering")

# =========================
# Main Workflow
# =========================

if run_button:

    with st.spinner("Running clustering pipeline..."):

        try:
            result = run_clustering(
                dataset=dataset,
                features=features,
                algorithm=algorithm,
                n_clusters=n_clusters,
                max_samples=max_samples,
                save_plots=save_plots
            )

            df = result["df"]
            labels = result["labels"]
            scores = result["scores"]
            figs = result["figs"]
            csv_path = result["csv_path"]

            df["cluster"] = labels

            st.success("✅ Clustering completed successfully")

            # =========================
            # Evaluation Metrics
            # =========================

            st.header("📊 Evaluation Metrics")

            col1, col2, col3 = st.columns(3)

            with col1:
                silhouette = scores.get("silhouette")
                st.metric(
                    "Silhouette Score",
                    f"{silhouette:.4f}" if silhouette is not None else "N/A"
                )

            with col2:
                ch_score = scores.get("calinski_harabasz")
                st.metric(
                    "Calinski-Harabasz",
                    f"{ch_score:.2f}" if ch_score is not None else "N/A"
                )

            with col3:
                db_score = scores.get("davies_bouldin")
                st.metric(
                    "Davies-Bouldin",
                    f"{db_score:.4f}" if db_score is not None else "N/A"
                )

            # =========================
            # Visualizations
            # =========================

            st.header("📈 Cluster Visualizations")

            tab1, tab2 = st.tabs(["PCA", "t-SNE"])

            with tab1:
                st.pyplot(figs["pca"])

            with tab2:
                st.pyplot(figs["tsne"])

            # =========================
            # Cluster Statistics
            # =========================

            st.header("📦 Cluster Statistics")

            cluster_stats = get_cluster_statistics(labels)

            stats_df = pd.DataFrame({
                "Cluster": list(cluster_stats["cluster_sizes"].keys()),
                "Documents": list(cluster_stats["cluster_sizes"].values())
            })

            st.dataframe(stats_df, use_container_width=True)

            st.markdown(f"""
            - **Total Clusters:** {cluster_stats['n_clusters']}
            - **Average Cluster Size:** {cluster_stats['avg_cluster_size']:.2f}
            - **Minimum Cluster Size:** {cluster_stats['min_cluster_size']}
            - **Maximum Cluster Size:** {cluster_stats['max_cluster_size']}
            - **Standard Deviation:** {cluster_stats['std_cluster_size']:.2f}
            """)

            # =========================
            # Cluster Interpretation
            # =========================

            st.header("🔍 Cluster Interpretation")

            top_terms = get_top_terms_per_cluster(
                texts=df["text"],
                labels=labels,
                n_terms=10
            )

            examples = get_cluster_examples(
                texts=df["text"],
                labels=labels,
                n_examples=3
            )

            for cluster_id in sorted(top_terms.keys()):

                with st.expander(f"Cluster {cluster_id}"):

                    st.subheader("Top Terms")

                    terms_df = pd.DataFrame(
                        top_terms[cluster_id],
                        columns=["Term", "Importance"]
                    )

                    st.dataframe(terms_df, use_container_width=True)

                    st.subheader("Example Documents")

                    for idx, example in enumerate(examples[cluster_id], start=1):
                        st.markdown(f"**Example {idx}:**")
                        st.write(example[:1000])

            # =========================
            # Dataset Preview
            # =========================

            st.header("🗂️ Clustered Dataset")

            st.dataframe(df.head(20), use_container_width=True)

            # =========================
            # Download
            # =========================

            st.header("⬇️ Download Results")

            csv_data = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Clustered CSV",
                data=csv_data,
                file_name="clustered_documents.csv",
                mime="text/csv"
            )

            st.info(f"CSV saved at: {csv_path}")

        except Exception as e:
            st.error(f"❌ Error occurred: {str(e)}")

else:
    st.info("Configure parameters and click 'Run Clustering'")
    