from pipelines.workflow import run_clustering

if __name__ == "__main__":
    run_clustering(dataset='news', features='tfidf', algorithm='kmeans', n_clusters=13, score='silhouette')