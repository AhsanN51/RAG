import os
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq
from typing import List, Dict, Any
import numpy as np

load_dotenv()


class RAGSearch:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "llama-3.3-70b-versatile",
        context_token_limit: int = 4000  # max tokens for context
    ):
        # Initialize vectorstore
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)

        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from src.data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()

        # Initialize LLM
        groq_api_key = os.getenv("GROQ_API_KEY", "")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not set in environment variables")
        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
        print(f"[INFO] Groq LLM initialized: {llm_model}")

        # Query history
        self.history: List[Dict[str, Any]] = []

        # Max tokens for context to avoid LLM limits
        self.context_token_limit = context_token_limit

    def query(
        self,
        question: str,
        top_k: int = 5,
        min_score: float = 0.2,
        summarize: bool = False
    ) -> Dict[str, Any]:

        # 1️⃣ Retrieve top_k chunks from vector store
        results_raw = self.vectorstore.query(question, top_k=top_k)

        # 2️⃣ Convert L2 distance to similarity (normalized 0-1)
        results = []
        for r in results_raw:
            similarity = np.exp(-r["distance"])  # better for L2 distance
            if similarity >= min_score:
                results.append({
                    "content": r["metadata"].get("text", ""),
                    "metadata": r["metadata"],
                    "similarity_score": similarity
                })

        # 3️⃣ Handle empty results
        if not results:
            answer = "No relevant context found."
            sources = []
            context = ""
        else:
            # Sort by similarity descending
            results.sort(key=lambda x: x["similarity_score"], reverse=True)

            # Combine chunk texts for context (truncate if too long)
            context = ""
            token_count = 0
            for doc in results:
                chunk_text = doc["content"]
                # crude token estimation: 1 token ≈ 4 chars
                chunk_tokens = len(chunk_text) // 4
                if token_count + chunk_tokens > self.context_token_limit:
                    break
                context += chunk_text + "\n\n"
                token_count += chunk_tokens

            # Prepare sources for frontend
            sources = [{
                "source_file": doc["metadata"].get("source_file", "unknown"),
                "file_type": doc["metadata"].get("file_type", "unknown"),
                "page": doc["metadata"].get("page", 1),
                "score": doc["similarity_score"],
                "preview": doc["content"][:120] + "..."
            } for doc in results]

            # 4️⃣ Construct prompt for LLM
            prompt = f"""Use the following context to answer the question concisely.
Context:
{context}
Question: {question}
Answer:"""

            # 5️⃣ Invoke LLM (handles list response)
            response = self.llm.invoke([prompt])
            if isinstance(response, list):
                answer = response[0].content
            else:
                answer = response.content

        # 6️⃣ Add citations to answer
        citations = [
            f"[{i+1}] {src['source_file']} (page {src['page']})" for i, src in enumerate(sources)
        ]
        answer_with_citations = (
            answer + "\n\nCitations:\n" + "\n".join(citations) if citations else answer
        )

        # 7️⃣ Optional summarization
        summary = None
        if summarize and answer:
            summary_prompt = f"Summarize the following answer in 2 sentences:\n{answer}"
            summary_resp = self.llm.invoke([summary_prompt])
            if isinstance(summary_resp, list):
                summary = summary_resp[0].content
            else:
                summary = summary_resp.content

        # 8️⃣ Store history
        self.history.append({
            "question": question,
            "answer": answer,
            "sources": sources,
            "summary": summary
        })

        # 9️⃣ Return structured result
        return {
            "question": question,
            "answer": answer_with_citations,
            "sources": sources,
            "summary": summary,
            "history": self.history
        }


# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    result = rag_search.query(
        "What is 'attention is all you need'?",
        top_k=3,
        min_score=0.1,
        summarize=True
    )
    print("\nFinal Answer:\n", result["answer"])
    print("\nSummary:\n", result["summary"])
    print("\nLast Query in History:\n", result["history"][-1])