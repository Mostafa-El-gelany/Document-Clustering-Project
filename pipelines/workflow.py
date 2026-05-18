import pandas as pd
from preprocessing.preprocess import preprocess_text
from core.constants import WIKIPEDIA_PATH
from features.apply_tfidf import apply_tfidf
from clustering.clustering_algorithms import (
    apply_dbscan,
    apply_gaussian_mixture,
    apply_hierarchical_clustering,
    apply_kmeans
)
from evaluation.scores import calculate_silhouette_score, calculate_all_scores
from features.apply_sentence_embedding import apply_sentence_embedding
from visualization.draw import draw_pca, draw_tsne
import os

def run_clustering(dataset, features, algorithm, n_clusters=20, score='silhouette', max_samples=1000, save_plots=False):
    """Run the full clustering pipeline and return results.

    Returns a dict with keys: df, df_clean, matrix, clusters, labels, scores, figs
    """
    # Load data
    if dataset == 'news':
        from sklearn.datasets import fetch_20newsgroups
        data = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
        df = pd.DataFrame({'text': data.data})
    else:
        df = pd.read_csv(WIKIPEDIA_PATH)

    df = df[['text']]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    if max_samples:
        df = df.head(max_samples)

    # Preprocess
    df_clean = preprocess_text(df.copy())

    # Features
    if features == 'tfidf':
        matrix = apply_tfidf(df_clean)
        # ensure dense matrix
        try:
            matrix = matrix.toarray()
        except Exception:
            pass
    elif features == 'sentence_embedding':
        matrix = apply_sentence_embedding(df_clean)
    else:
        raise ValueError('Unsupported features type')

    # Clustering
    if algorithm == 'kmeans':
        clusters = apply_kmeans(matrix, n_clusters=n_clusters)
    elif algorithm == 'hierarchical':
        clusters = apply_hierarchical_clustering(matrix, n_clusters=n_clusters)
    elif algorithm == 'gaussian_mixture':
        clusters = apply_gaussian_mixture(matrix, n_components=n_clusters)
    elif algorithm == 'dbscan':
        clusters = apply_dbscan(matrix)
    else:
        raise ValueError('Unsupported algorithm')

    # Labels
    if hasattr(clusters, 'predict'):
        labels = clusters.predict(matrix)
    else:
        labels = clusters.labels_

    # Scores
    # Calculate standard evaluation metrics
    try:
        scores = calculate_all_scores(matrix, labels)
    except Exception:
        scores = {'silhouette': None, 'calinski_harabasz': None, 'davies_bouldin': None}

    # Visualizations
    figs = {}
    os.makedirs('output', exist_ok=True)
    pca_path = None
    tsne_path = None
    if save_plots:
        pca_path = f"output/{dataset}_{features}_{algorithm}_pca.png"
        tsne_path = f"output/{dataset}_{features}_{algorithm}_tsne.png"

    fig_pca = draw_pca(matrix, labels, f'{algorithm.capitalize()} Clustering (PCA)', save_path=pca_path)
    fig_tsne = draw_tsne(matrix, labels, f'{algorithm.capitalize()} Clustering (t-SNE)', save_path=tsne_path)
    figs['pca'] = fig_pca
    figs['tsne'] = fig_tsne

    # Save dataframe with cluster labels
    save_df = df.copy()
    save_df['cluster'] = labels
    save_df.sort_values(by='cluster', inplace=True)
    csv_path = f'output/{dataset}_{features}_{algorithm}_clusters.csv'
    save_df.to_csv(csv_path, index=False)

    result = {
        'df': df,
        'df_clean': df_clean,
        'matrix': matrix,
        'clusters': clusters,
        'labels': labels,
        'scores': scores,
        'figs': figs,
        'csv_path': csv_path
    }

    return result

