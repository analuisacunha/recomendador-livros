"""Quais tags descrevem o conteúdo de um livro, e quais são ruído.

As tags do Goodreads são estantes criadas pelos leitores, e muitas não dizem
nada sobre o livro (`to-read`, `owned`, `kindle`, `read-in-2015`). A regra foi
montada na EDA (notebook 01, seção 7) e mora aqui para que o notebook e o
modelo de conteúdo usem exatamente a mesma.
"""

from __future__ import annotations

import re

import pandas as pd

# Estado de leitura, posse, formato, ano, avaliação pessoal, listas e nomes de
# sites. Tags de gênero e tema ficam de fora de propósito.
RUIDO = re.compile(r"""(?x)(?:
    to-?read | currently | ^reading | read-?(?:in-?)?(?:19|20)\d\d | (?:^|-)(?:19|20)\d\d(?:$|-) |
    ^read$ | re-?read | ^finished$ | (?:^|-)own(?:ed|s)?(?:-|$) | i-own | ^my- | ^books?$ | ^have |
    library | borrowed | bought | to-?buy | wish | maybe | ^tbr | someday |
    kindle | e-?books? | audio | audible | nook | ipad | paperback | hardcover |
    ^default$ | favou?rite | ^fav | all-time | (?:^|-)\d-stars? | ^stars? |
    abandon | dnf | did-not-finish | unfinished | gave-up | ^reviewed$ |
    shelfari | goodreads | book-?club | ^series$ | -list$ | ^english$
)""")

# Grafias diferentes para a mesma ideia, entre as tags de conteúdo mais usadas.
# Juntar evita que "ya" e "young-adult" contem como dois assuntos diferentes.
SINONIMOS = {
    "ya": "young-adult",
    "ya-fiction": "young-adult",
    "young-adult-fiction": "young-adult",
    "sci-fi": "science-fiction",
    "scifi": "science-fiction",
    "nonfiction": "non-fiction",
    "classic": "classics",
    "classic-literature": "classics",
    "historical": "historical-fiction",
    "graphic-novel": "graphic-novels",
    "children": "childrens",
    "children-s": "childrens",
    "childrens-books": "childrens",
    "dystopia": "dystopian",
    "fantasy-sci-fi": "sci-fi-fantasy",
    "mystery-thriller": "mystery",
    "thrillers": "thriller",
    "memoirs": "memoir",
    "biographies": "biography",
    "vampire": "vampires",
}

MIN_LIVROS = 10


def eh_ruido(nome: str) -> bool:
    return bool(RUIDO.search(nome))


def tags_de_conteudo(book_tags: pd.DataFrame, min_livros: int = MIN_LIVROS) -> pd.DataFrame:
    """book_tags (já na chave book_id, de `dados.carregar_book_tags`) só com tags de conteúdo.

    1. tira as tags de ruído;
    2. troca sinônimos pelo nome principal e soma as contagens que se juntaram
       no mesmo livro (aqui somar faz sentido: são pessoas diferentes usando
       grafias diferentes);
    3. tira tags presentes em menos de `min_livros` livros (a cauda de
       grafias raras, idiomas e piadas internas).

    Devolve colunas book_id, tag_name e count.
    """
    df = book_tags[~book_tags["tag_name"].str.contains(RUIDO)].copy()
    df["tag_name"] = df["tag_name"].replace(SINONIMOS)
    df = df.groupby(["book_id", "tag_name"], as_index=False, observed=True)["count"].sum()
    livros_por_tag = df.groupby("tag_name")["book_id"].transform("nunique")
    return df[livros_por_tag >= min_livros].reset_index(drop=True)
