from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)
import numpy as np

def calculate_silhouette_score(matrix, labels):
    """
    Calculate Silhouette Coefficient.
    Range: [-1, 1]. Higher values indicate well-separated clusters.
    """
    return silhouette_score(matrix, labels)

def calculate_calinski_harabasz_score(matrix, labels):
    """
    Calculate Calinski-Harabasz Index (Variance Ratio Criterion).
    Higher values indicate better-defined, more compact clusters.
    """
    return calinski_harabasz_score(matrix, labels)

def calculate_davies_bouldin_score(matrix, labels):
    """
    Calculate Davies-Bouldin Index.
    Lower values indicate better cluster separation.
    """
    return davies_bouldin_score(matrix, labels)

def calculate_all_scores(matrix, labels):
    """
    Calculate all evaluation metrics at once.
    Returns a dictionary with all scores.
    """
    scores = {
        'silhouette': calculate_silhouette_score(matrix, labels),
        'calinski_harabasz': calculate_calinski_harabasz_score(matrix, labels),
        'davies_bouldin': calculate_davies_bouldin_score(matrix, labels)
    }
    return scores

def print_evaluation_metrics(matrix, labels, algorithm_name):
    """
    Print all evaluation metrics in a formatted manner.
    """
    scores = calculate_all_scores(matrix, labels)
    
    print("\n" + "="*60)
    print(f"EVALUATION METRICS FOR {algorithm_name.upper()}")
    print("="*60)
    print(f"Silhouette Score: {scores['silhouette']:.4f} (Range: [-1, 1], Higher is better)")
    print(f"Calinski-Harabasz Index: {scores['calinski_harabasz']:.2f} (Higher is better)")
    print(f"Davies-Bouldin Index: {scores['davies_bouldin']:.4f} (Lower is better)")
    print("="*60 + "\n")
    
    return scores