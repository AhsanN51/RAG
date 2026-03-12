from flask import Flask, request, render_template, jsonify
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

app = Flask(__name__)

# Initialize vector store and RAG search once
print("[INFO] Loading vector store and RAGSearch...")
store = FaissVectorStore("faiss_store")
store.load()

rag_search = RAGSearch()

@app.route("/")
def home():
    return render_template("index6.html")

@app.route("/query", methods=["POST"])
def query():
    data = request.json
    question = data.get("question", "")
    top_k = int(data.get("top_k", 3))
    summarize = bool(data.get("summarize", False))

    if not question.strip():
        return jsonify({"error": "Empty question"}), 400

    result = rag_search.query(
        question=question,
        top_k=top_k,
        summarize=summarize
    )

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)