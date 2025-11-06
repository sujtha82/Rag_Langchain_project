from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

CHROMA_PATH = "chroma_db"

embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = pipeline("text-generation", model="gpt2")  # ✅ Local model

def get_chroma():
    return Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

def query_rag(query_text):
    db = get_chroma()
    results = db.similarity_search_with_relevance_scores(query_text, k=3)

    if not results:
        return "No relevant information found."

    context = " ".join([doc.page_content for doc, _ in results])
    prompt = f"Context:\n{context}\n\nQuestion: {query_text}\nAnswer:"
    answer = llm(prompt, max_new_tokens=150)[0]["generated_text"]
    return answer
