Document Clustering Platform
===========================

Overview
--------
This project implements a document clustering pipeline: preprocessing, feature extraction (TF-IDF / sentence embeddings), multiple clustering algorithms, evaluation metrics, visualization, and a Streamlit UI to run the pipeline interactively.

Key features
- Reusable modular architecture: `preprocessing/`, `features/`, `clustering/`, `evaluation/`, `visualization/`, `pipelines/`.
- Streamlit app: `streamlit_app.py` — uses `pipelines.workflow.run_clustering()` to run the pipeline.
- Reproducible defaults: `RANDOM_STATE = 42` used across algorithms.
- Output directory: `output/` (CSV and plot artifacts saved here).

Quickstart
----------
1. Create (or activate) a Python 3.9+ virtual environment.

2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Download language models and resources:

```bash
python -m spacy download en_core_web_md
python -m nltk.downloader stopwords
```

4. Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

By default the app opens at http://localhost:8501

Files of interest
-----------------
- `streamlit_app.py` — interactive web UI that orchestrates the pipeline.
- `pipelines/workflow.py` — single entrypoint `run_clustering(...)`; returns result dict (df, matrix, labels, scores, figs, csv_path).
- `preprocessing/preprocess.py` — text cleaning and tokenization utilities.
- `features/apply_tfidf.py` — TF-IDF feature extraction.
- `features/apply_sentence_embedding.py` — sentence-transformers embeddings.
- `clustering/clustering_algorithms.py` — implementations/wrappers for KMeans, Hierarchical, GMM, DBSCAN.
- `evaluation/scores.py` — silhouette, Calinski-Harabasz and Davies-Bouldin metrics.
- `evaluation/cluster_interpretation.py` — helpers to inspect clusters (top terms, examples).
- `visualization/draw.py` — plotting helpers (return matplotlib `Figure` objects).

Notes & tips
-----------
- For quick experiments, lower `Max Samples` in the Streamlit sidebar (e.g., 500).
- Sentence embeddings are more semantically powerful but slower and may require GPU for speed.
- Output CSV and saved figures are placed in the `output/` folder.
- If you changed `pipelines/workflow.py` earlier and then rolled it back, the Streamlit app expects the `run_clustering()` signature that returns a result dict. If you want me to reapply or revert changes, tell me and I'll follow your preference.

Troubleshooting
---------------
- If `streamlit` is not recognized, run it via the module: `python -m streamlit run streamlit_app.py`.
- If imports fail, ensure the virtualenv interpreter is the one used to run Streamlit.

Next steps
----------
- Run the app locally and verify outputs; I can start the server and stream logs if you want.
- Optional: add Docker/CI, unit tests, or small sample notebooks.

License
-------
Add a license as appropriate.
