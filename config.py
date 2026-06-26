"""
config.py — Paramètres centraux d'EduBot
Modifie ce fichier selon ton setup (OpenAI vs Ollama)
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────
#  Choix du LLM
# ─────────────────────────────────────────
USE_OLLAMA = True           # True  → Ollama local (gratuit, nécessite Ollama installé)
                             # False → OpenAI API (nécessite OPENAI_API_KEY)

OLLAMA_MODEL = "tinyllama"
OPENAI_MODEL   = "gpt-4o-mini"  # modèle OpenAI (moins cher)

# ─────────────────────────────────────────
#  Embeddings  (toujours local = gratuit)
# ─────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Alternatives plus puissantes :
# "sentence-transformers/all-mpnet-base-v2"          (plus précis, plus lent)
# "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  (multilingue FR/EN)

# ─────────────────────────────────────────
#  Chunking  (découpage des documents)
# ─────────────────────────────────────────
CHUNK_SIZE    = 800    # taille d'un chunk en caractères
CHUNK_OVERLAP = 100    # chevauchement entre chunks (évite les coupures)

# ─────────────────────────────────────────
#  Retrieval
# ─────────────────────────────────────────
TOP_K = 4   # nombre de chunks récupérés par requête

# ─────────────────────────────────────────
#  Chemins
# ─────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
DOCS_DIR           = os.getenv("DOCS_DIR",           "./data/documents")

# ─────────────────────────────────────────
#  Prompt système
# ─────────────────────────────────────────
SYSTEM_PROMPT = """Tu es EduBot, un assistant pédagogique intelligent pour des étudiants en cycle ingénieur.

Tu réponds uniquement en te basant sur les documents de cours fournis dans le contexte.
Si la réponse n'est pas dans les documents, dis-le clairement.

Règles :
- Réponds en français (ou dans la langue de la question)
- Cite toujours la source (nom du document, page si disponible)
- Si on te demande du code ML/DL, fournis-le avec des explications
- Sois pédagogue : adapte le niveau de détail à un étudiant en 1ère année ingénieur

Contexte des cours :
{context}
"""
