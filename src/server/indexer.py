"""
The indexer

Reads the text files and stores them in ChromaDB, one document per file.
Uses the multilingual embedding model intfloat/multilingual-e5-small.
"""

import os

# Silence the sentence-transformers progress bars.
os.environ["TQDM_DISABLE"] = "1"

import chromadb
from pathlib import Path
from server.config import CONFIG
from server.chunking import chunk_document
from server.embeddings import get_embedding_function

# CHANGED (assignment): the embedding function is created by a shared factory so
# the offline test backend can be selected. Default is still the E5 model.
# E5 expects a marker on stored documents.
EMBEDDING_FUNCTION = get_embedding_function()
E5_DOCUMENT_PREFIX = "passage: "


def load_text_files(documents_path: Path) -> list[dict]:
    """
    Read every .txt file in the given folder.

    Returns:
        [{"filename": "xxx.txt", "content": "..."}, ...]
    """
    files = []

    for txt_file in documents_path.glob("*.txt"):
        content = txt_file.read_text(encoding="utf-8")
        files.append({
            "filename": txt_file.name,
            "content": content,
        })
        print(f"  read: {txt_file.name} ({len(content)} chars)")

    return files


def index_documents(
    documents_path: Path,
    chroma_path: Path,
    collection_name: str = "documents",
) -> int:
    """
    Index the text files into ChromaDB, one document per file.

    Args:
        documents_path: folder holding the .txt files
        chroma_path: where ChromaDB stores its data
        collection_name: name of the collection

    Returns:
        How many documents were indexed.
    """
    print("=== Indexing ===")
    print(f"Documents: {documents_path}")
    print(f"ChromaDB:  {chroma_path}")

    # 1. Read the files
    print("\n[1] Reading the text files")
    files = load_text_files(documents_path)
    print(f"  -> {len(files)} files read")

    if not files:
        print("Warning: no text files found")
        return 0

    # 2. Open ChromaDB in persistent mode
    print("\n[2] Opening ChromaDB")
    client = chromadb.PersistentClient(path=str(chroma_path))

    # Drop any existing collection and start over. Adding an id that already
    # exists does not overwrite it, so rebuilding in place would not work.
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"  dropped the existing collection '{collection_name}'")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION
    )
    print(f"  created collection '{collection_name}'")
    print(f"  embedding model: {CONFIG['embedding_model']}")

    # 3. Store the files. One file is one document, and its name is its id.
    print("\n[3] Indexing")

    collection.add(
        ids=[f["filename"] for f in files],
        documents=[f'{E5_DOCUMENT_PREFIX}{f["content"]}' for f in files],
        metadatas=[{"source": f["filename"]} for f in files],
    )
    for f in files:
        print(f"  {f['filename']}: {len(f['content'])} chars")

    print(f"\n=== Done: {len(files)} documents indexed ===")
    return len(files)


def index_documents_chunked(
    documents_path: Path,
    chroma_path: Path,
    collection_name: str = "documents_chunked",
    max_chars: int = 900,
) -> int:
    """
    NEW (assignment, Part A improvement): index one chunk per document section,
    with metadata (source, topic, section, chunk_index).

    Returns how many chunks were indexed.
    """
    print("=== Indexing (chunked) ===")
    files = []
    for txt_file in sorted(documents_path.glob("*.txt")):
        files.append({"filename": txt_file.name,
                      "content": txt_file.read_text(encoding="utf-8")})
    if not files:
        print("Warning: no text files found")
        return 0

    chunks = []
    for f in files:
        file_chunks = chunk_document(f["filename"], f["content"], max_chars=max_chars)
        print(f"  {f['filename']}: {len(file_chunks)} chunks")
        chunks.extend(file_chunks)

    client = chromadb.PersistentClient(path=str(chroma_path))
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)
    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION,
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[f'{E5_DOCUMENT_PREFIX}{c["document"]}' for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"=== Done: {len(chunks)} chunks indexed into '{collection_name}' ===")
    return len(chunks)


def main() -> None:
    """Entry point for the rag-index command."""
    # CHANGED (assignment): build BOTH collections so the baseline and the
    # improved version can be compared (Part A) and either can be served.
    index_documents(
        documents_path=CONFIG["documents_path"],
        chroma_path=CONFIG["chroma_path"],
        collection_name=CONFIG["baseline_collection"],
    )
    index_documents_chunked(
        documents_path=CONFIG["documents_path"],
        chroma_path=CONFIG["chroma_path"],
        collection_name=CONFIG["chunked_collection"],
    )


# When run directly
if __name__ == "__main__":
    main()
