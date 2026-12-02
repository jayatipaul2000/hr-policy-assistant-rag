"""Build the vector store: load the handbook pages in data/, split them into
chunks, embed them with nomic-embed-text and save to vector_store.json.
Run once, and again whenever the files in data/ change."""
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import CHUNK_OVERLAP, CHUNK_SIZE, STORE_PATH, get_embeddings

DATA_DIR = Path(__file__).parent / "data"

docs = []
for path in sorted(DATA_DIR.glob("*.md")):
    for d in TextLoader(str(path), encoding="utf-8").load():
        d.metadata["source"] = path.stem          # used for citations
        docs.append(d)
print(f"Loaded {len(docs)} handbook pages")

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

store = InMemoryVectorStore.from_documents(chunks, embedding=get_embeddings())
store.dump(str(STORE_PATH))
print(f"Saved {STORE_PATH.name}")
