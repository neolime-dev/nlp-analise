import streamlit as st
import pdfplumber
import re
import pandas as pd
import nltk
from collections import Counter
from itertools import islice
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Configuração da página
st.set_page_config(page_title="Análise Estatística de Texto", layout="wide")

# Download de stopwords
@st.cache_resource
def load_nltk():
    nltk.download('stopwords')
    return nltk.corpus.stopwords.words('portuguese')

stopwords = load_nltk()

def extract_text_from_pdf(file):
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    return text

def preprocess_text(text):
    # Transformação para lowercase
    text = text.lower()
    # Eliminação de números
    text = re.sub(r'\d', '', text)
    # Eliminação de sinais de pontuação e caracteres especiais
    text = re.sub(r'[^\w\s]', '', text)
    # Eliminação de espaços extras
    text = re.sub(r'\s+', ' ', text).strip()
    # Tokenização
    tokens = re.findall(r'\w+', text)
    # Remoção de stopwords e palavras curtas
    tokens_limpos = [item for item in tokens if (item not in stopwords) and (len(item) > 2)]
    return tokens_limpos, text

def generate_ngrams(tokens, n):
    return [' '.join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def plot_bar_chart(data, title, x_label="Termo", y_label="Frequência"):
    if not data:
        st.warning(f"Sem dados para {title}")
        return
    
    words = [item[0] for item in data]
    freqs = [item[1] for item in data]
    
    fig = go.Figure(go.Bar(
        x=words,
        y=freqs,
        text=freqs,
        textposition='outside'
    ))
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        xaxis_tickangle=-45,
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

# Interface do Usuário
st.title("📊 Análise Estatística de Textos")
st.markdown("""
Esta aplicação realiza uma análise estatística de textos, extraindo termos mais frequentes, 
bigramas, trigramas e gerando uma nuvem de palavras.
""")

st.sidebar.header("Configurações de Entrada")
input_method = st.sidebar.radio("Escolha o método de entrada:", ("Texto Manual", "Upload de PDF"))

raw_text = ""

if input_method == "Texto Manual":
    raw_text = st.text_area("Digite ou cole seu texto aqui:", height=300)
else:
    uploaded_file = st.file_uploader("Carregue um arquivo PDF", type="pdf")
    if uploaded_file:
        with st.spinner("Extraindo texto do PDF..."):
            raw_text = extract_text_from_pdf(uploaded_file)
        st.success("Texto extraído com sucesso!")
        with st.expander("Ver texto extraído"):
            st.text(raw_text)

if raw_text:
    tokens, cleaned_text = preprocess_text(raw_text)
    
    if tokens:
        # Estatísticas Rápidas
        st.header("📈 Estatísticas Gerais")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total de Caracteres", len(raw_text))
        col2.metric("Total de Palavras (pós-limpeza)", len(tokens))
        col3.metric("Palavras Únicas", len(set(tokens)))
        
        # Tabs para diferentes análises
        tab1, tab2, tab3, tab4 = st.tabs(["Palavras", "Bigramas", "Trigramas", "Nuvem de Palavras"])
        
        num_items = st.sidebar.slider("Quantidade de itens nos gráficos", 5, 50, 20)
        
        with tab1:
            st.subheader(f"Top {num_items} Palavras")
            common_words = Counter(tokens).most_common(num_items)
            plot_bar_chart(common_words, f"{num_items} Palavras mais frequentes")
            
        with tab2:
            st.subheader(f"Top {num_items} Bigramas")
            bigrams = generate_ngrams(tokens, 2)
            common_bigrams = Counter(bigrams).most_common(num_items)
            plot_bar_chart(common_bigrams, f"{num_items} Bigramas mais frequentes")
            
        with tab3:
            st.subheader(f"Top {num_items} Trigramas")
            trigrams = generate_ngrams(tokens, 3)
            common_trigrams = Counter(trigrams).most_common(num_items)
            plot_bar_chart(common_trigrams, f"{num_items} Trigramas mais frequentes")
            
        with tab4:
            st.subheader("Nuvem de Palavras")
            if tokens:
                all_tokens_str = " ".join(tokens)
                wordcloud = WordCloud(
                    width=800, 
                    height=400, 
                    background_color="white",
                    colormap="viridis"
                ).generate(all_tokens_str)
                
                fig_wc, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis("off")
                st.pyplot(fig_wc)
        
        # Opção de Download
        st.sidebar.markdown("---")
        st.sidebar.subheader("Exportar Dados")
        st.sidebar.download_button(
            label="Baixar texto limpo (.txt)",
            data=cleaned_text,
            file_name="texto_limpo.txt",
            mime="text/plain"
        )
    else:
        st.warning("O texto fornecido não contém palavras válidas após a filtragem.")
else:
    st.info("Aguardando entrada de dados para iniciar a análise.")

st.markdown("---")
st.caption("Desenvolvido para a atividade de Tópicos em NLP.")
