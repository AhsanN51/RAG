from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

class RAGService:

    def __init__(self):
        self.docs = load_all_documents("data")

        self.store = FaissVectorStore("faiss_store")
        self.store.load()

        self.rag = RAGSearch()

    def search(self, query, top_k=3):
        results = self.store.query(query, top_k=top_k)

        summary = self.rag.search_and_summarize(query, top_k=top_k)

        sources = []
        for r in results:
            if isinstance(r, dict) and "source" in r:
                sources.append(r["source"])
            else:
                sources.append(str(r)[:200])

        return summary, sources