"""
chat_cli.py — Version terminal d'EduBot (sans Streamlit)
Utile pour tester rapidement le pipeline RAG

Utilisation :
    python chat_cli.py
"""

import os
import sys
from rag_chain import build_chain, format_sources


def main():
    print("\n" + "="*55)
    print("  🎓  EduBot — Mode Terminal")
    print("  Tape 'exit' pour quitter, 'clear' pour effacer")
    print("="*55 + "\n")

    # Chargement de la chaîne
    try:
        print("⏳ Chargement du moteur RAG…")
        chain = build_chain()
        print("✅ Prêt !\n")
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    chat_history = []

    while True:
        try:
            question = input("Toi  : ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAu revoir !")
            break

        if not question:
            continue
        if question.lower() == "exit":
            print("Au revoir !")
            break
        if question.lower() == "clear":
            chat_history = []
            print("🗑️  Historique effacé.\n")
            continue

        # Appel RAG
        result = chain({"question": question})
        answer = result.get("answer", "Pas de réponse trouvée.")
        sources = format_sources(result.get("source_documents", []))

        print(f"\nBot  : {answer}")
        if sources:
            print(f"\n{sources}")
        print()


if __name__ == "__main__":
    main()
