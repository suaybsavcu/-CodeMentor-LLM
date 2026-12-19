"""CodeMentor-LLM - Streamlit chat arayüzü.

Çalıştırma:
    export ANTHROPIC_API_KEY=...
    streamlit run app.py

Arayüz, CLI ile aynı `answer_question` akışını kullanır: retrieval -> LLM ->
[Kaynak N] atıf kontrolü. API anahtarı yalnızca ortam değişkeninden okunur.
"""
import streamlit as st

from embeddings import resolve_embed_model
from llm_chain import DEFAULT_MODEL, AnthropicLLM, answer_question, format_answer
from retriever import DEFAULT_TOP_K, Retriever

st.set_page_config(page_title="CodeMentor", page_icon="🧑‍🏫")
st.title("🧑‍🏫 CodeMentor — Ders Materyali Asistanı")

with st.sidebar:
    st.header("Ayarlar")
    db_path = st.text_input("ChromaDB klasörü", value="chroma_db")
    embed_model = st.text_input("Embedding modeli", value=resolve_embed_model(),
                                help="ingest.py'de kullanılan sentence-transformers modeli")
    top_k = st.slider("Getirilecek parça (top-k)", min_value=1, max_value=10, value=DEFAULT_TOP_K)
    use_max_distance = st.checkbox("Uzak parçaları ele (max distance)")
    max_distance = st.number_input("max distance", min_value=0.0, value=1.0, step=0.1,
                                   disabled=not use_max_distance)
    model = st.text_input("Model", value=DEFAULT_MODEL)
    if st.button("Sohbeti temizle"):
        st.session_state.messages = []


@st.cache_resource
def get_retriever(path: str, embedding_model: str) -> Retriever:
    return Retriever(path, embedding_model=embedding_model)


@st.cache_resource
def get_llm(model_name: str) -> AnthropicLLM:
    return AnthropicLLM(model_name)


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ders materyalleriyle ilgili bir soru sor...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Materyaller taranıyor..."):
                result = answer_question(
                    question,
                    get_retriever(db_path, embed_model),
                    get_llm(model),
                    top_k=top_k,
                    max_distance=max_distance if use_max_distance else None,
                )
            reply = format_answer(result, markdown=True)
        except Exception as exc:  # eksik API anahtarı, veritabanı ya da bağımlılık
            reply = f"⚠️ Cevap üretilemedi: {exc}"
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
