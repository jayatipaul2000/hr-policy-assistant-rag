"""Core RAG logic for the HR Policy Assistant.

Final configuration (picked from the experiments in results/):
  - embeddings: nomic-embed-text (no task prefixes)
  - chunks:     900 characters, 150 overlap
  - retrieval:  top-6 chunks
  - LLM:        Gemma 3 4B via Ollama, temperature 0

Run `python rag.py` to chat in the terminal.
"""
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

STORE_PATH = Path(__file__).parent / "vector_store.json"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "gemma3:4b"
CHUNK_SIZE, CHUNK_OVERLAP = 900, 150
TOP_K = 6

PROMPT = """You are an HR policy assistant for GitLab employees.
Answer the question using ONLY the context below.
If the answer is not in the context, say: "I couldn't find this in the handbook."
If the policy depends on the employee's country, say so clearly.
Keep the answer short and clear.

Context:
{context}

Question: {question}
Answer:"""


def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL)


def get_llm():
    return ChatOllama(model=CHAT_MODEL, temperature=0, num_ctx=4096)


def load_store():
    """Load the vector store saved by build_index.py."""
    if not STORE_PATH.exists():
        raise FileNotFoundError("vector_store.json not found - run `python build_index.py` first.")
    return InMemoryVectorStore.load(str(STORE_PATH), embedding=get_embeddings())


def retrieve(question, store, k=TOP_K):
    return store.similarity_search(question, k=k)


def ask(question, store, llm, k=TOP_K):
    """Retrieve the k best chunks, then answer only from them. Returns (answer, sources, docs)."""
    docs = retrieve(question, store, k)
    context = "\n\n".join(f"[Source: {d.metadata['source']}]\n{d.page_content}" for d in docs)
    answer = llm.invoke(PROMPT.format(context=context, question=question)).content
    sources = sorted({d.metadata["source"] for d in docs})
    return answer, sources, docs


if __name__ == "__main__":
    store, llm = load_store(), get_llm()
    while True:
        q = input("\nAsk a question (or 'quit'): ").strip()
        if q.lower() == "quit":
            break
        answer, sources, _ = ask(q, store, llm)
        print("\nAnswer:", answer)
        print("Sources:", ", ".join(sources))
