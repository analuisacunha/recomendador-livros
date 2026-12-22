"""Download, carga e checagem de qualidade do dataset goodbooks-10k.

Este módulo é a única porta de entrada dos dados no projeto: notebooks,
modelos e a demo carregam tudo por aqui, para que tipos, junções e limpezas
sejam sempre os mesmos.

Uso pela linha de comando (a partir da raiz do projeto):

    python -m src.dados            # baixa o que faltar e roda as checagens
    python -m src.dados --amostras # também regera data/sample/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests

# Pastas do projeto, calculadas a partir deste arquivo para funcionar
# de qualquer diretório em que o comando for rodado.
RAIZ = Path(__file__).resolve().parent.parent
PASTA_RAW = RAIZ / "data" / "raw"
PASTA_AMOSTRA = RAIZ / "data" / "sample"

URL_BASE = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
ARQUIVOS = ["ratings.csv", "books.csv", "book_tags.csv", "tags.csv", "to_read.csv"]

# Valores esperados segundo o README do dataset. As checagens comparam com eles.
N_LIVROS = 10_000
N_USUARIOS = 53_424


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def baixar_dados(pasta: Path = PASTA_RAW, forcar: bool = False) -> list[Path]:
    """Baixa os CSVs para `pasta`, pulando os que já existem.

    O download é feito em blocos (stream) para não carregar os 69 MB do
    ratings.csv inteiros na memória, e grava primeiro num arquivo .parcial:
    se a conexão cair no meio, não fica um CSV pela metade que pareça completo.
    """
    pasta.mkdir(parents=True, exist_ok=True)
    caminhos = []
    for nome in ARQUIVOS:
        destino = pasta / nome
        caminhos.append(destino)
        if destino.exists() and not forcar:
            print(f"  já existe: {nome}")
            continue
        print(f"  baixando: {nome} ...", flush=True)
        parcial = destino.with_suffix(".parcial")
        with requests.get(URL_BASE + nome, stream=True, timeout=60) as resposta:
            resposta.raise_for_status()
            with open(parcial, "wb") as arquivo:
                for bloco in resposta.iter_content(chunk_size=1 << 20):
                    arquivo.write(bloco)
        parcial.replace(destino)
    return caminhos


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
# Tipos menores que o int64 padrão: o ratings.csv tem 6 milhões de linhas,
# e int32/int8 reduzem a memória de ~140 MB para ~55 MB.

def carregar_ratings(pasta: Path = PASTA_RAW) -> pd.DataFrame:
    """Notas de 1 a 5. Adiciona a coluna `ordem`.

    O arquivo original está ordenado por tempo (os usuários aparecem
    intercalados), mas não tem data. A coluna `ordem` guarda a posição da
    linha para que a etapa 3 possa fazer um split temporal (esconder as
    últimas notas de cada usuário) mesmo depois de filtros e reordenações.
    """
    df = pd.read_csv(
        pasta / "ratings.csv",
        dtype={"user_id": "int32", "book_id": "int16", "rating": "int8"},
    )
    df["ordem"] = pd.RangeIndex(len(df), dtype="int32")
    return df


def carregar_livros(pasta: Path = PASTA_RAW) -> pd.DataFrame:
    """Metadados dos livros.

    ISBNs são lidos como texto: como número, o pandas perde zeros à esquerda
    e transforma o isbn13 em notação científica (9.78043902348e+12).
    """
    return pd.read_csv(
        pasta / "books.csv",
        dtype={
            "book_id": "int16",
            "goodreads_book_id": "int64",
            "best_book_id": "int64",
            "work_id": "int64",
            "isbn": "string",
            "isbn13": "string",
            "original_publication_year": "Int16",  # inteiro que aceita vazio
            "language_code": "string",
        },
    )


def carregar_tags(pasta: Path = PASTA_RAW) -> pd.DataFrame:
    """Tradução de tag_id para o nome da tag."""
    # keep_default_na=False: sem isso, tags com nomes como "null" ou "nan"
    # virariam valores vazios.
    return pd.read_csv(
        pasta / "tags.csv", dtype={"tag_id": "int32", "tag_name": "string"},
        keep_default_na=False,
    )


def carregar_book_tags_bruto(pasta: Path = PASTA_RAW) -> pd.DataFrame:
    """book_tags.csv como vem no arquivo, indexado por goodreads_book_id."""
    return pd.read_csv(
        pasta / "book_tags.csv",
        dtype={"goodreads_book_id": "int64", "tag_id": "int32", "count": "int32"},
    )


def carregar_quero_ler(pasta: Path = PASTA_RAW) -> pd.DataFrame:
    """Pares usuário e livro marcados como "quero ler" (to_read.csv)."""
    return pd.read_csv(
        pasta / "to_read.csv", dtype={"user_id": "int32", "book_id": "int16"}
    )


def carregar_book_tags(pasta: Path = PASTA_RAW) -> pd.DataFrame:
    """Tags por livro já na chave `book_id`, limpas e com o nome da tag.

    Por que a junção: book_tags.csv usa `goodreads_book_id`, mas ratings.csv
    e to_read.csv usam `book_id` (1 a 10.000). A ponte é o books.csv.

    Limpezas (ver "Decisões" no PLANO.md):
    - contagens negativas (6 linhas com -1) são descartadas: não existe
      "menos uma pessoa" marcando uma tag, então é erro do arquivo;
    - pares livro e tag repetidos (8 casos) ficam com a maior contagem:
      os valores repetidos são iguais ou quase iguais (6066 e 6065), o que
      indica a mesma estante extraída duas vezes; somar dobraria o peso.
    """
    bruto = carregar_book_tags_bruto(pasta)
    livros = carregar_livros(pasta)[["book_id", "goodreads_book_id"]]
    tags = carregar_tags(pasta)

    df = bruto[bruto["count"] > 0]
    df = df.groupby(["goodreads_book_id", "tag_id"], as_index=False)["count"].max()
    df = df.merge(livros, on="goodreads_book_id", how="inner")
    df = df.merge(tags, on="tag_id", how="left")
    return df[["book_id", "tag_id", "tag_name", "count"]].sort_values(
        ["book_id", "count"], ascending=[True, False], ignore_index=True
    )


def carregar_tudo(pasta: Path = PASTA_RAW) -> dict[str, pd.DataFrame]:
    """As cinco tabelas de uma vez, com book_tags já na chave book_id."""
    return {
        "ratings": carregar_ratings(pasta),
        "livros": carregar_livros(pasta),
        "tags": carregar_tags(pasta),
        "book_tags": carregar_book_tags(pasta),
        "quero_ler": carregar_quero_ler(pasta),
    }


# ---------------------------------------------------------------------------
# Checagens de qualidade
# ---------------------------------------------------------------------------

def checar_qualidade(
    pasta: Path = PASTA_RAW, completo: bool = True
) -> dict[str, int | float | bool]:
    """Roda as checagens e devolve um dicionário com os números.

    `completo=False` desliga as comparações com os totais do dataset inteiro
    (10.000 livros, 53.424 usuários), para rodar nas amostras.
    """
    ratings = carregar_ratings(pasta)
    livros = carregar_livros(pasta)
    tags = carregar_tags(pasta)
    bt_bruto = carregar_book_tags_bruto(pasta)
    bt = carregar_book_tags(pasta)
    quero_ler = carregar_quero_ler(pasta)

    r = {}
    # ratings
    r["ratings_linhas"] = len(ratings)
    r["ratings_usuarios"] = ratings["user_id"].nunique()
    r["ratings_livros"] = ratings["book_id"].nunique()
    r["ratings_pares_duplicados"] = int(ratings.duplicated(["user_id", "book_id"]).sum())
    r["ratings_nota_fora_1_a_5"] = int((~ratings["rating"].between(1, 5)).sum())
    r["ratings_livro_sem_metadado"] = int((~ratings["book_id"].isin(livros["book_id"])).sum())
    r["ratings_min_notas_por_usuario"] = int(ratings.groupby("user_id").size().min())
    # livros
    r["livros_linhas"] = len(livros)
    r["livros_book_id_unico"] = bool(livros["book_id"].is_unique)
    r["livros_goodreads_id_unico"] = bool(livros["goodreads_book_id"].is_unique)
    # book_tags
    r["book_tags_linhas_brutas"] = len(bt_bruto)
    r["book_tags_contagem_negativa"] = int((bt_bruto["count"] <= 0).sum())
    r["book_tags_pares_duplicados"] = int(
        bt_bruto.duplicated(["goodreads_book_id", "tag_id"]).sum()
    )
    r["book_tags_tag_sem_nome"] = int((~bt_bruto["tag_id"].isin(tags["tag_id"])).sum())
    r["book_tags_linhas_limpas"] = len(bt)
    # a checagem mais importante: algum livro perde as tags na junção?
    r["livros_sem_tags_apos_juncao"] = int((~livros["book_id"].isin(bt["book_id"])).sum())
    # quero ler
    r["quero_ler_linhas"] = len(quero_ler)
    r["quero_ler_tambem_avaliados"] = len(
        quero_ler.merge(ratings[["user_id", "book_id"]], on=["user_id", "book_id"])
    )

    if completo:
        r["ids_livros_1_a_10000"] = bool(
            ratings["book_id"].between(1, N_LIVROS).all()
            and r["ratings_livros"] == N_LIVROS
        )
        r["ids_usuarios_1_a_53424"] = bool(
            ratings["user_id"].between(1, N_USUARIOS).all()
            and r["ratings_usuarios"] == N_USUARIOS
        )
    return r


def imprimir_resumo(resultado: dict) -> None:
    largura = max(len(k) for k in resultado)
    for chave, valor in resultado.items():
        texto = f"{valor:,}".replace(",", ".") if isinstance(valor, int) and not isinstance(valor, bool) else valor
        print(f"  {chave:<{largura}}  {texto}")


# ---------------------------------------------------------------------------
# Amostras para testes
# ---------------------------------------------------------------------------

def gerar_amostras(
    origem: Path = PASTA_RAW, destino: Path = PASTA_AMOSTRA,
    n_usuarios: int = 10, semente: int = 42,
) -> None:
    """Recorte pequeno e coerente do dataset para testes rápidos.

    Sorteia usuários e leva junto só o que eles tocam: as notas e o "quero ler"
    deles, os livros envolvidos, as tags desses livros e os nomes dessas tags.
    Assim as junções funcionam na amostra do mesmo jeito que no dataset todo.
    Os arquivos têm o mesmo formato dos originais, então as funções de carga
    servem para os dois.
    """
    destino.mkdir(parents=True, exist_ok=True)
    ratings = pd.read_csv(origem / "ratings.csv")
    usuarios = ratings["user_id"].drop_duplicates().sample(n_usuarios, random_state=semente)
    r = ratings[ratings["user_id"].isin(usuarios)]  # mantém a ordem original (tempo)

    quero_ler = pd.read_csv(origem / "to_read.csv")
    q = quero_ler[quero_ler["user_id"].isin(usuarios)]

    livros = pd.read_csv(origem / "books.csv", dtype=str, keep_default_na=False)
    ids = set(r["book_id"]) | set(q["book_id"])
    lv = livros[livros["book_id"].astype(int).isin(ids)]

    bt = pd.read_csv(origem / "book_tags.csv")
    b = bt[bt["goodreads_book_id"].isin(lv["goodreads_book_id"].astype(int))]
    # só as 10 tags mais fortes de cada livro, para a amostra ficar pequena
    b = b.groupby("goodreads_book_id", sort=False).head(10)

    tags = pd.read_csv(origem / "tags.csv", keep_default_na=False)
    t = tags[tags["tag_id"].isin(b["tag_id"])]

    r.to_csv(destino / "ratings.csv", index=False)
    q.to_csv(destino / "to_read.csv", index=False)
    lv.to_csv(destino / "books.csv", index=False)
    b.to_csv(destino / "book_tags.csv", index=False)
    t.to_csv(destino / "tags.csv", index=False)
    print(f"  amostra: {len(usuarios)} usuários, {len(r)} notas, {len(lv)} livros, {len(b)} tags de livro")


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Baixa e checa o goodbooks-10k.")
    parser.add_argument("--forcar", action="store_true", help="baixa de novo mesmo se já existir")
    parser.add_argument("--amostras", action="store_true", help="regera data/sample/")
    args = parser.parse_args()

    print("Download:")
    baixar_dados(forcar=args.forcar)
    print("\nChecagens de qualidade:")
    imprimir_resumo(checar_qualidade())
    if args.amostras:
        print("\nAmostras:")
        gerar_amostras()


if __name__ == "__main__":
    main()
