"""Testes da etapa 5: regra de tags e modelo de conteúdo, com um mini catálogo.

Livros 1 a 3 são de fantasia, 4 a 6 de suspense; 7 só tem tags de ruído.
"""

import numpy as np
import pandas as pd
import pytest

from src import tags
from src.modelos.conteudo import Conteudo


def bt(linhas):
    return pd.DataFrame(linhas, columns=["book_id", "tag_name", "count"])


CATALOGO = bt([
    (1, "fantasy", 50), (1, "dragons", 20), (1, "to-read", 900),
    (2, "fantasy", 40), (2, "dragons", 10), (2, "magic", 5),
    (3, "fantasy", 30), (3, "magic", 25),
    (4, "thriller", 50), (4, "crime", 20),
    (5, "thriller", 40), (5, "crime", 30),
    (6, "thriller", 10), (6, "crime", 5), (6, "magic", 1),
    (7, "owned", 10), (7, "kindle", 5),
])


# --- regra de tags ---------------------------------------------------------------

@pytest.mark.parametrize("nome", ["to-read", "currently-reading", "owned", "books-i-own", "kindle",
                                  "read-in-2015", "2016", "favorites", "5-stars", "dnf", "book-club"])
def test_tags_de_ruido(nome):
    assert tags.eh_ruido(nome)


@pytest.mark.parametrize("nome", ["fantasy", "young-adult", "historical-fiction", "small-town",
                                  "comic-books", "classics", "science-fiction", "brown"])
def test_tags_de_conteudo_nao_sao_ruido(nome):
    # "small-town" e "brown" têm "own" no meio, mas não são sobre posse
    assert not tags.eh_ruido(nome)


def test_sinonimos_viram_um_so_e_somam():
    df = tags.tags_de_conteudo(bt([(1, "ya", 3), (1, "young-adult", 4)]), min_livros=1)
    assert df.to_dict("records") == [{"book_id": 1, "tag_name": "young-adult", "count": 7}]


def test_tag_rara_sai():
    df = tags.tags_de_conteudo(bt([(1, "fantasy", 1), (2, "fantasy", 1), (1, "rara", 9)]), min_livros=2)
    assert set(df["tag_name"]) == {"fantasy"}


# --- modelo -----------------------------------------------------------------------

def treino_padrao():
    # leitor 1 gostou de fantasia (livro 1); leitor 2 gostou de suspense (4) e
    # não gostou de fantasia (2); leitor 3 não deu nenhuma nota alta
    return pd.DataFrame({
        "user_id": [1, 2, 2, 3],
        "book_id": [1, 4, 2, 5],
        "rating":  [5, 5, 1, 2],
    })


@pytest.fixture
def modelo():
    return Conteudo(CATALOGO, min_livros=1, n_livros=7).treinar(treino_padrao())


def test_quem_gostou_de_fantasia_recebe_fantasia(modelo):
    assert set(modelo.recomendar(1, n=2)) == {2, 3}


def test_perfil_usa_so_os_livros_de_que_gostou(modelo):
    # leitor 2 deu 1 para o livro 2 (fantasia): o perfil é só suspense
    assert modelo.recomendar(2, n=2) == [5, 6]


def test_leitor_sem_nota_alta_usa_tudo_que_leu(modelo):
    # leitor 3 só deu 2 para o livro 5 (suspense): sem esse recurso, o perfil ficaria vazio
    assert modelo.recomendar(3, n=1) == [4]


def test_livro_so_com_ruido_nunca_aparece(modelo):
    for u in (1, 2, 3):
        assert 7 not in modelo.recomendar(u, n=6)


def test_lote_igual_ao_individual(modelo):
    lote = modelo.recomendar_lote([1, 2, 3], n=3)
    assert lote == {u: modelo.recomendar(u, n=3) for u in (1, 2, 3)}


def test_recomendar_para_livros_escolhidos(modelo):
    recs = modelo.recomendar_para_livros([4, 5], n=2)
    assert recs[0] == 6
    assert 4 not in recs and 5 not in recs


def test_tags_principais_explicam_o_livro(modelo):
    assert set(modelo.tags_principais(4, 2)) == {"thriller", "crime"}


def test_sem_log_a_tag_mais_marcada_pesa_mais():
    com_log = Conteudo(CATALOGO, min_livros=1, n_livros=7).treinar(treino_padrao())
    sem_log = Conteudo(CATALOGO, sublinear_tf=False, min_livros=1, n_livros=7).treinar(treino_padrao())
    # no livro 6, thriller (10) e crime (5) ficam mais próximos com o log
    razao = lambda m: m.itens_[6, list(m.vocabulario_).index("thriller")] / m.itens_[6, list(m.vocabulario_).index("crime")]
    assert razao(com_log) < razao(sem_log)
