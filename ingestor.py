"""
ingestor.py — Chargement et indexation des documents de cours

Utilisation :
    python ingestor.py                    # indexe tout ./data/documents/
    python ingestor.py mon_cours.pdf      # indexe un seul fichier
"""

import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    Docx2txtLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

import config


# ─────────────────────────────────────────────────────────────
#  1.  Chargement des documents
# ─────────────────────────────────────────────────────────────

LOADERS = {
    ".pdf":  PyMuPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt":  TextLoader,
    ".md":   TextLoader,
}

def load_file(filepath: str):
    """Charge un fichier et retourne une liste de Document LangChain."""
    ext = Path(filepath).suffix.lower()
    loader_cls = LOADERS.get(ext)
    if loader_cls is None:
        print(f"  ⚠️  Format non supporté : {filepath} (ignoré)")
        return []
    try:
        loader = loader_cls(filepath)
        docs = loader.load()
        # Ajoute le nom du fichier comme metadata
        for doc in docs:
            doc.metadata["source_file"] = Path(filepath).name
        return docs
    except Exception as e:
        print(f"  ❌ Erreur lors du chargement de {filepath} : {e}")
        return []


def load_directory(directory: str):
    """Charge tous les fichiers supportés d'un dossier."""
    docs = []
    files = [
        f for f in Path(directory).rglob("*")
        if f.suffix.lower() in LOADERS
    ]
    if not files:
        print(f"⚠️  Aucun document trouvé dans {directory}")
        return []

    print(f"📂 {len(files)} fichier(s) trouvé(s) dans {directory}")
    for f in tqdm(files, desc="Chargement"):
        docs.extend(load_file(str(f)))
    return docs


# ─────────────────────────────────────────────────────────────
#  2.  Chunking (découpage)
# ─────────────────────────────────────────────────────────────

def split_documents(docs):
    """Découpe les documents en chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "!", "?", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"✂️  {len(docs)} doc(s) → {len(chunks)} chunks")
    return chunks


# ─────────────────────────────────────────────────────────────
#  3.  Embeddings + Vector Store
# ─────────────────────────────────────────────────────────────

def get_embedding_model():
    """Charge le modèle d'embeddings (téléchargé automatiquement)."""
    print(f"🔢 Chargement des embeddings : {config.EMBEDDING_MODEL}")
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},   # remplace par "cuda" si GPU dispo
        encode_kwargs={"normalize_embeddings": True},
    )


def index_documents(chunks, embedding_model):
    """Crée ou met à jour la base vectorielle ChromaDB."""
    os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)

    print(f"💾 Indexation dans ChromaDB → {config.CHROMA_PERSIST_DIR}")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )
    vectorstore.persist()
    print(f"✅ {len(chunks)} chunks indexés avec succès !")
    return vectorstore


# ─────────────────────────────────────────────────────────────
#  4.  Point d'entrée
# ─────────────────────────────────────────────────────────────

def run(source: str = None):
    source = source or config.DOCS_DIR
    os.makedirs(config.DOCS_DIR, exist_ok=True)

    # Chargement
    if os.path.isfile(source):
        docs = load_file(source)
    elif os.path.isdir(source):
        docs = load_directory(source)
    else:
        print(f"❌ Source introuvable : {source}")
        sys.exit(1)

    if not docs:
        print("❌ Aucun document chargé. Ajoute des PDFs dans ./data/documents/")
        sys.exit(1)

    # Pipeline RAG
    chunks = split_documents(docs)
    embeddings = get_embedding_model()
    index_documents(chunks, embeddings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexe des documents pour EduBot")
    parser.add_argument("source", nargs="?", help="Fichier ou dossier à indexer")
    args = parser.parse_args()
    run(args.source)
