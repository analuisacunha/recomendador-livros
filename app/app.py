"""Demo do recomendador de livros.

Rodar a partir da raiz do projeto:

    python -m src.demo          # uma vez, gera os artefatos (cerca de 1 minuto)
    streamlit run app/app.py

Dá para abrir já com livros escolhidos pela URL, útil para compartilhar:
    http://localhost:8501/?livros=2,7,5
"""

import sys
from pathlib import Path

import streamlit as st

# deixa a app importar src/ quando roda com "streamlit run app/app.py"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.demo import NOMES, Recomendador  # noqa: E402

MAX_LIVROS = 10

EXPLICACOES = {
    "popularidade": "Os livros que mais gente avaliou com 4 ou 5. É igual para todo mundo: "
                    "só tira os que você escolheu. É a linha de base.",
    "conteudo": "Compara as tags dos livros (gênero, tema, cenário) com as dos livros que você "
                "escolheu. Não usa a opinião de outros leitores.",
    "svd": "Aprende padrões de gosto com 6 milhões de notas: quem gostou do que você gostou, "
           "também gostou destes. Foi o modelo que mais acertou na avaliação.",
}

st.set_page_config(page_title="Recomendador de livros", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Carregando os modelos...")
def carregar() -> Recomendador:
    return Recomendador()


try:
    rec = carregar()
except FileNotFoundError as erro:
    st.error(str(erro))
    st.stop()

st.title("Recomendador de livros")
st.write(
    "Escolha de 3 a 10 livros de que você gostou e veja o que cada um dos três modelos "
    "recomendaria. Dados: [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k), "
    "10 mil livros e 6 milhões de notas do Goodreads."
)

# --- escolha dos livros -----------------------------------------------------------

opcoes = rec.catalogo.index.tolist()  # já ordenado do mais avaliado para o menos


def ids_da_url() -> list[int]:
    """Lê ?livros=1,2,3 da URL, ignorando o que não for id válido."""
    bruto = st.query_params.get("livros", "")
    ids = []
    for parte in bruto.split(","):
        if parte.strip().isdigit() and int(parte) in rec.catalogo.index:
            ids.append(int(parte))
    return ids[:MAX_LIVROS]


escolhidos = st.multiselect(
    "Livros de que você gostou",
    options=opcoes,
    default=ids_da_url(),
    format_func=rec.rotulo,
    max_selections=MAX_LIVROS,
    placeholder="Digite parte do título, em inglês (ex.: Hobbit, Pride, Gone Girl)",
)
st.query_params["livros"] = ",".join(map(str, escolhidos))

if not escolhidos:
    st.info("Escolha pelo menos um livro para ver as recomendações.")
    st.stop()
if len(escolhidos) < 3:
    st.caption("Com 3 livros ou mais as recomendações ficam mais estáveis.")

# --- recomendações ----------------------------------------------------------------

n = st.slider("Quantas recomendações por modelo", 3, 10, 5)
resultado = rec.recomendar(escolhidos, n)

colunas = st.columns(3)
for coluna, (chave, titulo) in zip(colunas, NOMES.items()):
    with coluna:
        st.subheader(titulo)
        st.caption(EXPLICACOES[chave])
        livros = resultado[chave]
        if not livros:
            st.warning("Este modelo não tem informação suficiente sobre os livros escolhidos.")
            continue
        for _, livro in rec.detalhes(livros).iterrows():
            capa, texto = st.columns([1, 4])
            capa.image(livro["small_image_url"], width=50)
            ano = livro["original_publication_year"]
            ano = f", {int(ano)}" if ano == ano else ""  # ano == ano é falso para NaN
            texto.markdown(
                f"**{livro['title']}**  \n{str(livro['authors']).split(',')[0]}{ano} · "
                f"nota média {livro['average_rating']:.2f}"
            )

st.divider()
st.caption(
    "Como os modelos foram avaliados: o README do projeto traz a comparação completa "
    "(precision@10, recall@10 e cobertura do catálogo)."
)
