from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from langchain_core.documents import Document
from src.data_loader import load_all_documents


class EmbeddingPipeline:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)
        print(f"[INFO] Loaded embedding model: {model_name}")

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks and preserve original metadata.
        Returns a list of LangChain Document objects with metadata.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " "]  # Removed empty string
        )

        all_chunks = []
        for doc in documents:
            chunks = splitter.split_text(doc.page_content)
            for chunk_text in chunks:
                chunk_doc = Document(
                    page_content=chunk_text,
                    metadata=dict(doc.metadata)  # copy original metadata
                )
                all_chunks.append(chunk_doc)

        print(f"[INFO] Split {len(documents)} documents into {len(all_chunks)} chunks.")
        return all_chunks

    def embed_chunks(self, chunks: List[Document]) -> np.ndarray:
        """
        Generate embeddings for a list of document chunks.
        """
        texts = [chunk.page_content for chunk in chunks]
        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        embeddings = np.array(
            self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        )
        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        return embeddings


# Example usage
if __name__ == "__main__":
    docs = load_all_documents("data")  # Should return LangChain Document objects
    emb_pipe = EmbeddingPipeline()
    chunks = emb_pipe.chunk_documents(docs)
    embeddings = emb_pipe.embed_chunks(chunks)

    print("[INFO] Example embedding:", embeddings[0] if len(embeddings) > 0 else None)
    print("[INFO] Example chunk metadata:", chunks[0].metadata if chunks else None)