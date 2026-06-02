import faiss
import numpy as np

from data import b
from utils import clean_text
from model_loader import embedding_model

clean_comments = [clean_text(x["text"]) for x in b]

embeddings = embedding_model.encode(clean_comments)

embeddings = np.array(embeddings).astype("float32")

faiss.normalize_L2(embeddings)

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)