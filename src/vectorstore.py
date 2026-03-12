import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer
from src.embedding import EmbeddingPipeline
from langchain_core.documents import Document
from src.data_loader import load_all_documents


class FaissVectorStore:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.index = None
        self.metadata = []

        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print(f"[INFO] Loaded embedding model: {embedding_model}")

    # ----------------------------------------------------
    # Build vector store from raw documents
    # ----------------------------------------------------
    def build_from_documents(self, documents: List[Document]):
        if not documents:
            print("[WARNING] No documents provided to build vector store.")
            return

        print(f"[INFO] Building vector store from {len(documents)} raw documents...")

        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        # Split documents into chunks (each chunk preserves metadata)
        chunks = emb_pipe.chunk_documents(documents)
        print(f"[INFO] Generated {len(chunks)} chunks")

        # Generate embeddings
        embeddings = emb_pipe.embed_chunks(chunks)

        # Extract metadata from each chunk directly
        metadatas = [chunk.metadata for chunk in chunks]

        # Add embeddings and metadata to FAISS
        self.add_embeddings(
            np.array(embeddings).astype("float32"),
            metadatas
        )

        self.save()
        print(f"[INFO] Vector store built and saved to {self.persist_dir}")

    # ----------------------------------------------------
    # Add embeddings to FAISS
    # ----------------------------------------------------
    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        dim = embeddings.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)

        if metadatas:
            self.metadata.extend(metadatas)

        print(f"[INFO] Added {embeddings.shape[0]} vectors to Faiss index.")

    # ----------------------------------------------------
    # Save index + metadata
    # ----------------------------------------------------
    def save(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")

        faiss.write_index(self.index, faiss_path)

        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

        print(f"[INFO] Saved Faiss index and metadata to {self.persist_dir}")

    # ----------------------------------------------------
    # Load index + metadata
    # ----------------------------------------------------
    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")

        if not os.path.exists(faiss_path) or not os.path.exists(meta_path):
            print("[ERROR] Faiss index or metadata file not found. Build the store first.")
            return

        self.index = faiss.read_index(faiss_path)

        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        print(f"[INFO] Loaded Faiss index and metadata from {self.persist_dir}")

    # ----------------------------------------------------
    # Search using embedding
    # ----------------------------------------------------
    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        if self.index is None:
            print("[ERROR] Faiss index not loaded.")
            return []

        D, I = self.index.search(query_embedding, top_k)
        results = []

        for idx, dist in zip(I[0], D[0]):
            meta = self.metadata[idx] if idx < len(self.metadata) else {}
            results.append({
                "index": int(idx),
                "distance": float(dist),
                "metadata": meta
            })

        return results

    # ----------------------------------------------------
    # Query using text
    # ----------------------------------------------------
    def query(self, query_text: str, top_k: int = 5):
        print(f"[INFO] Querying vector store for: '{query_text}'")
        query_emb = self.model.encode([query_text], convert_to_numpy=True).astype("float32")
        return self.search(query_emb, top_k=top_k)


# --------------------------------------------------------
# Example usage
# --------------------------------------------------------
if __name__ == "__main__":
    docs = load_all_documents("data")

    if not docs:
        print("[ERROR] No documents found in 'data' folder. Exiting.")
        exit(1)

    store = FaissVectorStore(
        persist_dir="faiss_store",
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=1000,
        chunk_overlap=200
    )

    # Build the vector store
    store.build_from_documents(docs)

    # Load the store (optional)
    store.load()

    # Query example
    results = store.query("What is attention mechanism?", top_k=3)

    for r in results:
        print("\n--- Result ---")
        print("Distance:", r["distance"])
        print("Source File:", r["metadata"].get("source_file"))
        print("File Type:", r["metadata"].get("file_type"))
        print("Text Snippet:", r["metadata"].get("text")[:200])