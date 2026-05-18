from sklearn.decomposition import PCA   
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import dendrogram, linkage
import numpy as np


def draw_pca(matrix, labels, title, save_path=None):
    """
    Visualize clusters using PCA reduction.
    
    Parameters:
    -----------
    matrix : np.ndarray
        Feature matrix
    labels : np.ndarray
        Cluster labels
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    pca = PCA(n_components=2, random_state=42)
    reduced_data = pca.fit_transform(matrix)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(reduced_data[:, 0], reduced_data[:, 1], c=labels, cmap='viridis', alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    ax.set_ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    fig.colorbar(scatter, ax=ax, label='Cluster Label')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PCA visualization saved to {save_path}")

    return fig


def draw_tsne(matrix, labels, title, save_path=None):
    """
    Visualize clusters using t-SNE reduction.
    
    Parameters:
    -----------
    matrix : np.ndarray
        Feature matrix
    labels : np.ndarray
        Cluster labels
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    tsne = TSNE(n_components=2, random_state=42)
    reduced_data = tsne.fit_transform(matrix)

    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(reduced_data[:, 0], reduced_data[:, 1], c=labels, cmap='viridis', alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel('t-SNE Component 1')
    ax.set_ylabel('t-SNE Component 2')
    fig.colorbar(scatter, ax=ax, label='Cluster Label')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE visualization saved to {save_path}")

    return fig


def draw_dendrogram(matrix, title, save_path=None, truncate_mode='lastp', p=30):
    """
    Visualize hierarchical clustering as a dendrogram.
    
    Parameters:
    -----------
    matrix : np.ndarray
        Feature matrix (using euclidean distance)
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    truncate_mode : str
        Truncation mode ('lastp', 'lastk', 'none')
    p : int
        Number of clusters to show (for 'lastp' mode)
    """
    # Subsample for large datasets to avoid computational complexity
    if matrix.shape[0] > 1000:
        indices = np.random.choice(matrix.shape[0], size=500, replace=False)
        matrix_sample = matrix[indices]
        print(f"Dendrogram computed on {len(indices)} samples (original: {matrix.shape[0]})")
    else:
        matrix_sample = matrix
    
    # Compute linkage
    Z = linkage(matrix_sample, method='ward')
    
    # Create dendrogram
    fig, ax = plt.subplots(figsize=(15, 7))
    dendrogram(
        Z,
        ax=ax,
        truncate_mode=truncate_mode,
        p=p,
        leaf_rotation=90,
        leaf_font_size=10
    )
    ax.set_title(title)
    ax.set_xlabel('Cluster Index')
    ax.set_ylabel('Distance')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Dendrogram saved to {save_path}")

    return fig