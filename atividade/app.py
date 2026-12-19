import joblib
import streamlit as st
from comum import limpar_texto, MODELOS

st.set_page_config(page_title="Triagem de chamados", page_icon="📋")


@st.cache_resource
def carregar_modelos():
    return (joblib.load(MODELOS / "modelo_categoria.pkl"),
            joblib.load(MODELOS / "modelo_responsavel.pkl"))


st.title("Triagem de chamados")
st.write("Descreva o problema para receber uma categoria e uma indicação de responsável.")
try:
    modelo_categoria, modelo_responsavel = carregar_modelos()
except FileNotFoundError:
    st.error("Execute python treinar_modelos.py antes de abrir a interface.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for mensagem in st.session_state.messages:
    with st.chat_message(mensagem["role"]):
        st.markdown(mensagem["content"])

if prompt := st.chat_input("Ex.: Notebook superaquecendo"):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    texto = limpar_texto(prompt)
    if not texto or modelo_categoria.named_steps["tfidfvectorizer"].transform([texto]).nnz == 0:
        resposta = "Não encontrei termos conhecidos. Descreva o chamado com mais detalhes para triagem manual."
    else:
        categoria = modelo_categoria.predict([texto])[0]
        responsavel = modelo_responsavel.predict([texto])[0]
        p_categoria = modelo_categoria.predict_proba([texto])[0].max()
        p_responsavel = modelo_responsavel.predict_proba([texto])[0].max()
        resposta = (f"**Categoria** {categoria}\n\n"
                   f"**Responsável sugerido** {responsavel}\n\n"
                   f"Pontuação do modelo para categoria {p_categoria:.1%}\n\n"
                   f"Pontuação do modelo para responsável {p_responsavel:.1%}\n\n"
                   "As pontuações são estimativas do modelo. Confirme o encaminhamento.")
    with st.chat_message("assistant"):
        st.markdown(resposta)
    st.session_state.messages.append({"role": "assistant", "content": resposta})

