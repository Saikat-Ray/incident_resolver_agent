from pathlib import Path

import shutil

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter
)

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from config import (
    RUNBOOK_PATH,
    DB_PATH,
    COLLECTION_NAME,
    INCIDENT_CATEGORIES,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


RUNBOOK_CATEGORY = "p01"


def load_runbook():
    if not RUNBOOK_PATH.exists():
        raise FileNotFoundError(f"Runbook path {RUNBOOK_PATH} does not exist.") 

    text = RUNBOOK_PATH.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError(f"Runbook file {RUNBOOK_PATH} is empty.")
    return text

def split_runbook(text: str):
    """Split the runbook text into chunks using a Markdown header splitter."""
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("# ", "Heading 1"),
                             ("## ", "Heading 2"),
                             ("### ", "Heading 3"),
                             ("#### ", "Heading 4"),
                             ("##### ", "Heading 5"),
                             ("###### ", "Heading 6")],
        strip_headers=False
    )

    sections = markdown_splitter.split_text(text)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        )

    chunks = text_splitter.split_text(sections)
    return chunks

def tag_chunks(chunks, category):
    if category not in INCIDENT_CATEGORIES:
        raise ValueError(f"Category '{category}' is not defined in INCIDENT_CATEGORIES.")

    category_info = INCIDENT_CATEGORIES[category]

    for index, chunk in enumerate(chunks):
        chunk.metadata.update({
            "source": RUNBOOK_PATH.name,
            "category": category,
            "category_name": category_info["name"],
            "knowledge_type": "runbook",
            "chunk_id": index
        }) 

    # Preserve the section heading for traceability
    chunk.metadata["procedure_heading"] = (
        chunk.metadata.get("Heading 2", "")
    )

    return chunks

def create_vector_store(chunks):
    if not chunks:
        raise ValueError("No chunks to store in the vector database.")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # POC only: rebuild  the entire local vector database.
    db_directory = Path(DB_PATH)
    if db_directory.exists():
        shutil.rmtree(db_directory)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=DB_PATH
    )

def ingest_runbook():
    runbook_text = load_runbook()
    chunks = split_runbook(runbook_text)
    tagged_chunks = tag_chunks(chunks, RUNBOOK_CATEGORY)
    create_vector_store(tagged_chunks)
    print(f"Runbook ingested and stored in vector database at {DB_PATH}.")

if __name__ == "__main__":
    ingest_runbook()
    