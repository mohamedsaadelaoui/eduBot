import streamlit as st
import time
import os
from pathlib import Path

st.set_page_config(page_title='EduBot', page_icon='🎓', layout='wide')

st.markdown('''
<style>
.main-header{font-size:1.8rem;font-weight:600;color:#534AB7}
.source-box{background:#f0f4ff;border-left:3px solid #534AB7;padding:0.6rem 1rem;border-radius:4px;font-size:0.85rem;margin-top:0.5rem}
</style>
''', unsafe_allow_html=True)

import config
from rag_chain import build_chain, format_sources
from ingestor import run as ingest_run
from langchain_core.messages import HumanMessage, AIMessage

if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'chain' not in st.session_state:
    st.session_state.chain = None
if 'chain_loaded' not in st.session_state:
    st.session_state.chain_loaded = False

with st.sidebar:
    st.markdown('## 🎓 EduBot')
    chroma_exists = os.path.exists(config.CHROMA_PERSIST_DIR)
    if chroma_exists:
        st.success('✅ Base de cours chargée')
    else:
        st.warning('⚠️ Aucune base indexée')
    st.divider()
    st.markdown('### 📂 Ajouter des cours')
    uploaded_files = st.file_uploader('Dépose tes PDFs', type=['pdf','docx','txt','md'], accept_multiple_files=True)
    if uploaded_files and st.button('📥 Indexer', use_container_width=True):
        os.makedirs(config.DOCS_DIR, exist_ok=True)
        for f in uploaded_files:
            dest = Path(config.DOCS_DIR) / f.name
            with open(dest, 'wb') as fout:
                fout.write(f.read())
        with st.spinner('Indexation...'):
            try:
                ingest_run(config.DOCS_DIR)
                st.session_state.chain = None
                st.session_state.chain_loaded = False
                st.success('✅ Indexé !')
                st.rerun()
            except Exception as e:
                st.error(f'Erreur : {e}')
    st.divider()
    st.caption(f'LLM : {config.OLLAMA_MODEL if config.USE_OLLAMA else config.OPENAI_MODEL}')
    st.caption(f'Chunks : {config.TOP_K}')
    if st.button('🗑️ Effacer conversation', use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown('### 💡 Exemples')
    for ex in ['Explique la descente de gradient','Différence CNN vs RNN ?','Code PyTorch réseau de neurones','Quiz sur le chapitre 1']:
        if st.button(ex, use_container_width=True, key=ex):
            st.session_state['pending'] = ex
            st.rerun()

st.markdown('<p class="main-header">🎓 EduBot</p>', unsafe_allow_html=True)
st.caption('Assistant RAG basé sur tes cours')

if not st.session_state.chain_loaded and os.path.exists(config.CHROMA_PERSIST_DIR):
    with st.spinner('Chargement du moteur RAG...'):
        try:
            st.session_state.chain = build_chain()
            st.session_state.chain_loaded = True
        except Exception as e:
            st.error(f'Erreur : {e}')

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])
        if msg.get('sources'):
            st.markdown(f'<div class="source-box">{msg["sources"]}</div>', unsafe_allow_html=True)

pending = st.session_state.pop('pending', None)
user_input = st.chat_input('Pose ta question...') or pending

if user_input and st.session_state.chain:
    st.session_state.messages.append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.markdown(user_input)

    with st.chat_message('assistant'):
        with st.spinner('Recherche dans tes cours...'):
            try:
                history = []
                for m in st.session_state.messages[:-1]:
                    if m['role'] == 'user':
                        history.append(HumanMessage(content=m['content']))
                    else:
                        history.append(AIMessage(content=m['content']))

                result = st.session_state.chain.invoke({
                    'question': user_input,
                    'chat_history': history,
                })
                answer = result.get('answer', 'Pas de réponse.')
                sources_str = format_sources(result.get('source_docs', []))

                placeholder = st.empty()
                displayed = ''
                for char in answer:
                    displayed += char
                    placeholder.markdown(displayed + '▌')
                    time.sleep(0.008)
                placeholder.markdown(displayed)

                if sources_str:
                    st.markdown(f'<div class="source-box" style="color:blue">{sources_str}</div>', unsafe_allow_html=True)

                st.session_state.messages.append({'role': 'assistant', 'content': answer, 'sources': sources_str})
            except Exception as e:
                st.error(f'Erreur : {e}')

elif user_input and not st.session_state.chain:
    st.warning('⚠️ Indexe d abord des documents !')
