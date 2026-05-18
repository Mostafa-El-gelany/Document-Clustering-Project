"""
Clustering Algorithms Module
Implements K-Means, Hierarchical Clustering, Gaussian Mixture Models, and DBSCAN
All algorithms use fixed random seeds for reproducibility.
"""

from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN
import numpy as np

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def apply_kmeans(matrix, n_clusters, random_state=RANDOM_STATE):
    """
    Apply K-Means clustering.
    
    Parameters:
    -----------
    matrix : np.ndarray
        Feature matrix
    n_clusters : int
        Number of clusters
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    kmeans : KMeans object
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    kmeans.fit(matrix)
    print(f'✓ K-Means completed')
    print(f'  Inertia: {kmeans.inertia_:.2f}')
    print(f'  Number of clusters: {n_clusters}')
    return kmeans


def apply_hierarchical_clustering(matrix, n_clusters, linkage_method='ward'):
    """
    Apply Hierarchical (Agglomerative) Clustering.
    
    Parameters:
    -----------
    matrix : np.ndarray
        Feature matrix
    n_clusters : int
        Number of clusters
    linkage_method : str
        Linkage method ('ward', 'complete', 'average', 'single')
    
    Returns:
    --------
    hierarchical : AgglomerativeClustering object
    """
    hierarchical = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method
    )
    hierarchical.fit(matrix)
    print(f'✓ Hierarchical Clustering completed')
    print(f'  Linkage method: {linkage_method}')
    print(f'  Number of clusters: {n_clusters}')
    return hierarchical


def apply_gaussian_mixture(matrix, n_components, random_state=RANDOM_STATE):
    """
    Apply Gaussian Mixture Models (GMM).
    
    Parameters:
    -----------
    matrix : np.ndarray
        Feature matrix
    n_components : int
        Number of components (clusters)
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    gmm : GaussianMixture object
    """
    gmm = GaussianMixture(
        n_components=n_components,
        random_state=random_state,
        n_init=10
    )
    gmm.fit(matrix)
    print(f'✓ Gaussian Mixture Models completed')
    print(f'  Log-Likelihood: {gmm.score(matrix):.2f}')
    print(f'  BIC: {gmm.bic(matrix):.2f}')
    print(f'  AIC: {gmm.aic(matrix):.2f}')
    print(f'  Number of components: {n_components}')
    return gmm


def apply_dbscan(matrix, eps=0.5, min_samples=5):
    """
    Apply DBSCAN clustering.
    
    Parameters:
    -----------
    matrix : np.ndarray
        Feature matrix
    eps : float
        Maximum distance between samples
    min_samples : int
        Minimum number of samples in neighborhood
    
    Returns:
    --------
    dbscan : DBSCAN object
    """
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    dbscan.fit(matrix)
    
    n_clusters = len(set(dbscan.labels_)) - (1 if -1 in dbscan.labels_ else 0)
    n_noise = list(dbscan.labels_).count(-1)
    
    print(f'✓ DBSCAN completed')
    print(f'  Estimated number of clusters: {n_clusters}')
    print(f'  Number of noise points: {n_noise}')
    print(f'  eps: {eps}, min_samples: {min_samples}')
    return dbscan
