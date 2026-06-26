import os
import config
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage

def load_llm():
    if config.USE_OLLAMA:
        print(f'Ollama : {config.OLLAMA_MODEL}')
        return Ollama(model=config.OLLAMA_MODEL, temperature=0.2)
    else:
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError('OPENAI_API_KEY manquant !')
        return ChatOpenAI(model=config.OPENAI_MODEL, temperature=0.2, openai_api_key=api_key)

def load_vectorstore():
    if not os.path.exists(config.CHROMA_PERSIST_DIR):
        raise FileNotFoundError('Base vectorielle introuvable. Lance : python ingestor.py')
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    vectorstore = Chroma(
        persist_directory=config.CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
    )
    print(f'Vector store : {vectorstore._collection.count()} chunks')
    return vectorstore

def build_chain():
    llm = load_llm()
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type='similarity',
        search_kwargs={'k': config.TOP_K},
    )

    prompt = ChatPromptTemplate.from_messages([
        ('system', '''Tu es EduBot, un assistant pedagogique pour etudiants en cycle ingenieur.
Reponds uniquement en te basant sur le contexte fourni.
Si la reponse n est pas dans le contexte, dis-le clairement.
Cite toujours la source. Sois pedagogique.

Contexte :
{context}'''),
        MessagesPlaceholder(variable_name='chat_history'),
        ('human', '{question}'),
    ])

    def format_docs(docs):
        return '\n\n'.join(doc.page_content for doc in docs)

    chain = (
        RunnablePassthrough.assign(
            context=lambda x: format_docs(retriever.invoke(x['question'])),
            source_docs=lambda x: retriever.invoke(x['question']),
        )
        | RunnablePassthrough.assign(
            answer=prompt | llm | StrOutputParser()
        )
    )

    return chain

def format_sources(source_docs) -> str:
    if not source_docs:
        return ''
    seen = set()
    lines = ['Sources :']
    for doc in source_docs:
        name = doc.metadata.get('source_file', 'Document inconnu')
        page = doc.metadata.get('page', '')
        ref = f'{name}' + (f' (page {int(page)+1})' if page != '' else '')
        if ref not in seen:
            seen.add(ref)
            lines.append(f'  - {ref}')
    return '\n'.join(lines)
