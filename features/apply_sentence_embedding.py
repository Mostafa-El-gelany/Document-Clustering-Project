from sentence_transformers import SentenceTransformer
import torch

def apply_sentence_embedding(df):
    model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda' if torch.cuda.is_available() else 'cpu')
    embeddings = model.encode(df['text'].tolist())
    return embeddings