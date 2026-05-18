"""
Cluster Interpretation Module
Provides functions to analyze and understand cluster characteristics:
- Top terms per cluster (for TF-IDF features)
- Example documents from each cluster
- Cluster size statistics
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def get_top_terms_per_cluster(texts, labels, vectorizer=None, n_terms=5):
    """
    Extract top TF-IDF terms for each cluster.
    
    Parameters:
    -----------
    texts : list or pd.Series
        Original text documents
    labels : np.ndarray
        Cluster labels
    vectorizer : TfidfVectorizer, optional
        Pre-fitted TF-IDF vectorizer. If None, will be fitted.
    n_terms : int
        Number of top terms to extract per cluster
    
    Returns:
    --------
    dict : Dictionary mapping cluster_id -> list of (term, importance) tuples
    """
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(texts)
    else:
        tfidf_matrix = vectorizer.transform(texts)
    
    feature_names = vectorizer.get_feature_names_out()
    top_terms = {}
    
    for cluster_id in np.unique(labels):
        # Get indices of documents in this cluster
        cluster_mask = labels == cluster_id
        
        # Get mean TF-IDF values for terms in this cluster
        cluster_tfidf = tfidf_matrix[cluster_mask].mean(axis=0)
        
        # Get top terms
        top_indices = cluster_tfidf.A1.argsort()[-n_terms:][::-1]
        top_terms[cluster_id] = [
            (feature_names[i], float(cluster_tfidf.A1[i]))
            for i in top_indices
        ]
    
    return top_terms


def get_cluster_examples(texts, labels, n_examples=3):
    """
    Extract representative example documents from each cluster.
    
    Parameters:
    -----------
    texts : list or pd.Series
        Original text documents
    labels : np.ndarray
        Cluster labels
    n_examples : int
        Number of example documents per cluster
    
    Returns:
    --------
    dict : Dictionary mapping cluster_id -> list of example texts
    """
    if isinstance(texts, pd.Series):
        texts = texts.values
    
    examples = {}
    
    for cluster_id in np.unique(labels):
        # Get documents in this cluster
        cluster_mask = labels == cluster_id
        cluster_texts = texts[cluster_mask]
        
        # Select first n_examples (could be made smarter with distance to centroid)
        n = min(n_examples, len(cluster_texts))
        examples[cluster_id] = list(cluster_texts[:n])
    
    return examples


def get_cluster_statistics(labels):
    """
    Get basic statistics about clusters.
    
    Parameters:
    -----------
    labels : np.ndarray
        Cluster labels
    
    Returns:
    --------
    dict : Dictionary with cluster statistics
    """
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    stats = {
        'n_clusters': len(unique_labels),
        'cluster_sizes': dict(zip(unique_labels, counts)),
        'avg_cluster_size': counts.mean(),
        'min_cluster_size': counts.min(),
        'max_cluster_size': counts.max(),
        'std_cluster_size': counts.std()
    }
    
    return stats


def print_cluster_analysis(texts, labels, vectorizer=None, n_terms=5, n_examples=2):
    """
    Print comprehensive cluster analysis including top terms, examples, and statistics.
    
    Parameters:
    -----------
    texts : list or pd.Series
        Original text documents
    labels : np.ndarray
        Cluster labels
    vectorizer : TfidfVectorizer, optional
        Pre-fitted TF-IDF vectorizer
    n_terms : int
        Number of top terms to show per cluster
    n_examples : int
        Number of example documents per cluster
    """
    print("\n" + "="*80)
    print("CLUSTER INTERPRETATION AND ANALYSIS")
    print("="*80)
    
    # Get statistics
    stats = get_cluster_statistics(labels)
    print(f"\nCluster Statistics:")
    print(f"  Total Clusters: {stats['n_clusters']}")
    print(f"  Average Cluster Size: {stats['avg_cluster_size']:.2f}")
    print(f"  Min/Max Cluster Size: {stats['min_cluster_size']}/{stats['max_cluster_size']}")
    print(f"  Std Dev Cluster Size: {stats['std_cluster_size']:.2f}\n")
    
    # Get top terms
    top_terms = get_top_terms_per_cluster(texts, labels, vectorizer, n_terms)
    
    print(f"Top {n_terms} Terms per Cluster:")
    print("-"*80)
    for cluster_id in sorted(top_terms.keys()):
        cluster_size = stats['cluster_sizes'][cluster_id]
        print(f"\nCluster {cluster_id} (size: {cluster_size} documents):")
        print(f"  Top Terms: {', '.join([f'{term}({score:.3f})' for term, score in top_terms[cluster_id]])}")
    
    # Get examples
    examples = get_cluster_examples(texts, labels, n_examples)
    
    print(f"\n\nExample Documents from Each Cluster:")
    print("-"*80)
    for cluster_id in sorted(examples.keys()):
        print(f"\nCluster {cluster_id}:")
        for i, example in enumerate(examples[cluster_id], 1):
            # Truncate long examples for readability
            example_text = example[:150] + "..." if len(example) > 150 else example
            print(f"  Example {i}: {example_text}")
    
    print("\n" + "="*80 + "\n")
    
    return {
        'statistics': stats,
        'top_terms': top_terms,
        'examples': examples
    }
