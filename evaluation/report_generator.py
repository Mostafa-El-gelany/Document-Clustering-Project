"""
Report Generation Module
Creates comprehensive analysis reports for clustering results
"""

import json
import os
from datetime import datetime


def generate_report(
    dataset_name,
    algorithm_name,
    features_type,
    n_clusters,
    evaluation_scores,
    cluster_analysis,
    preprocessing_stats=None,
    output_dir='output'
):
    """
    Generate a comprehensive analysis report.
    
    Parameters:
    -----------
    dataset_name : str
        Name of the dataset used
    algorithm_name : str
        Name of the clustering algorithm
    features_type : str
        Type of features (tfidf, sentence_embedding)
    n_clusters : int
        Number of clusters
    evaluation_scores : dict
        Dictionary with evaluation metrics
    cluster_analysis : dict
        Dictionary with cluster analysis results
    preprocessing_stats : dict, optional
        Statistics about preprocessing
    output_dir : str
        Directory to save the report
    """
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_name = f"{dataset_name}_{algorithm_name}_{features_type}_{timestamp}"
    report_path = os.path.join(output_dir, f"{report_name}_report.json")
    
    report = {
        'timestamp': datetime.now().isoformat(),
        'dataset': {
            'name': dataset_name
        },
        'clustering': {
            'algorithm': algorithm_name,
            'features': features_type,
            'n_clusters': n_clusters
        },
        'evaluation_metrics': evaluation_scores,
        'cluster_analysis': {
            'statistics': cluster_analysis.get('statistics', {}),
            'top_terms': {
                str(k): v for k, v in cluster_analysis.get('top_terms', {}).items()
            },
            'n_examples': len(next(iter(cluster_analysis.get('examples', {}).values()), []))
        },
        'preprocessing': preprocessing_stats or {}
    }
    
    # Save JSON report
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Create human-readable text report
    text_report_path = os.path.join(output_dir, f"{report_name}_report.txt")
    with open(text_report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("DOCUMENT CLUSTERING ANALYSIS REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("CONFIGURATION\n")
        f.write("-"*80 + "\n")
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Clustering Algorithm: {algorithm_name}\n")
        f.write(f"Feature Extraction: {features_type}\n")
        f.write(f"Number of Clusters: {n_clusters}\n\n")
        
        f.write("EVALUATION METRICS\n")
        f.write("-"*80 + "\n")
        for metric, value in evaluation_scores.items():
            f.write(f"{metric}: {value:.4f}\n")
        f.write("\n")
        
        f.write("CLUSTER STATISTICS\n")
        f.write("-"*80 + "\n")
        stats = cluster_analysis.get('statistics', {})
        f.write(f"Total Clusters: {stats.get('n_clusters', 'N/A')}\n")
        f.write(f"Average Cluster Size: {stats.get('avg_cluster_size', 'N/A'):.2f}\n")
        f.write(f"Min/Max Cluster Size: {stats.get('min_cluster_size', 'N/A')}/{stats.get('max_cluster_size', 'N/A')}\n")
        f.write(f"Std Dev Cluster Size: {stats.get('std_cluster_size', 'N/A'):.2f}\n\n")
        
        f.write("TOP TERMS PER CLUSTER\n")
        f.write("-"*80 + "\n")
        top_terms = cluster_analysis.get('top_terms', {})
        for cluster_id in sorted(top_terms.keys()):
            terms = top_terms[cluster_id]
            terms_str = ', '.join([f"{term}({score:.3f})" for term, score in terms])
            f.write(f"Cluster {cluster_id}: {terms_str}\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"\n✓ Reports saved:")
    print(f"  JSON: {report_path}")
    print(f"  Text: {text_report_path}")
    
    return report_path, text_report_path


def print_summary(dataset_name, algorithm_name, features_type, evaluation_scores):
    """
    Print a summary of clustering results.
    """
    print("\n" + "="*80)
    print("CLUSTERING SUMMARY")
    print("="*80)
    print(f"Dataset: {dataset_name}")
    print(f"Algorithm: {algorithm_name}")
    print(f"Features: {features_type}")
    print("\nEvaluation Metrics:")
    for metric, value in evaluation_scores.items():
        print(f"  {metric}: {value:.4f}")
    print("="*80 + "\n")
