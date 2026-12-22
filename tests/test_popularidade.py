"""Testes do modelo de popularidade (etapa 4), com um mini dataset feito à mão.

Livro 1: muitas notas, médias (3 notas 3)        -> ganha em "contagem"
Livro 2: duas notas 5 e uma 4                     -> ganha em "positivos"
Livro 3: uma nota 5 só                            -> ganharia numa média simples
Livro 4: ninguém leu no treino                    -> nunca é recomendado
"""

import numpy as np
import pandas as pd
import pytest

from src.modelos.popularidade import Popularidade

TREINO = pd.DataFrame({
    "user_id": [1, 2, 3, 4, 1, 2, 5, 6],
    "book_id": [1, 1, 1, 1, 2, 2, 2, 3],
    "rating":  [3, 3, 3, 2, 5, 5, 4, 5],
})


def modelo(criterio, **kw):
    return Popularidade(criterio, n_livros=4, **kw).treinar(TREINO)


def test_contagem_ordena_pelo_numero_de_notas():
    assert modelo("contagem").ranking(3) == [1, 2, 3]


def test_positivos_conta_so_notas_4_ou_5():
    # livro 2 tem 3 positivas, livro 3 tem 1, livro 1 tem 0
    assert modelo("positivos").ranking(3) == [2, 3, 1]


def test_media_bayesiana_puxa_livro_com_poucas_notas_para_a_media_geral():
    m = modelo("media_bayesiana", m=2)
    media_geral = TREINO["rating"].mean()  # 30 / 8 = 3,75
    # livro 3: 1 nota 5 -> (1/3)*5 + (2/3)*3,75
    assert m.pontos_[3] == pytest.approx(5 / 3 + 2 / 3 * media_geral)
    # com m = 2, o livro 2 (3 notas, média 4,67) passa o livro 3 (1 nota 5)
    assert m.ranking(2) == [2, 3]


def test_media_bayesiana_sem_m_usa_a_mediana_das_contagens():
    # contagens: livro 1 = 4, livro 2 = 3, livro 3 = 1 -> mediana 3
    assert modelo("media_bayesiana").m_usado_ == 3


def test_livro_sem_notas_nunca_e_recomendado():
    m = modelo("positivos")
    assert np.isneginf(m.pontos_[4])
    assert 4 not in m.recomendar(99, n=4)


def test_tira_os_livros_que_o_leitor_ja_leu():
    # leitor 1 leu os livros 1 e 2 -> só sobra o 3
    assert modelo("positivos").recomendar(1, n=3) == [3]


def test_todos_os_leitores_recebem_a_mesma_ordem():
    m = modelo("positivos")
    assert m.recomendar(98, n=3) == m.recomendar(99, n=3)


def test_criterio_invalido_da_erro():
    with pytest.raises(ValueError):
        Popularidade("outro")
