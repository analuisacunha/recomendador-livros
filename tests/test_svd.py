"""Testes do SVD (etapa 6) com dois grupos de gosto bem separados.

Leitores 1 a 3 leem fantasia (livros 1, 2, 3); leitores 4 a 6 leem suspense
(livros 4, 5, 6). O leitor 7 leu só fantasia (1 e 2) e o 8 só suspense (4).
"""

import numpy as np
import pandas as pd
import pytest

from src.modelos.svd import SVD


def treino():
    linhas = []
    for u in (1, 2, 3):
        linhas += [(u, 1, 5), (u, 2, 4), (u, 3, 5)]
    for u in (4, 5, 6):
        linhas += [(u, 4, 5), (u, 5, 4), (u, 6, 5)]
    linhas += [(7, 1, 5), (7, 2, 5), (8, 4, 4)]
    return pd.DataFrame(linhas, columns=["user_id", "book_id", "rating"])


@pytest.fixture
def modelo():
    return SVD(k=2, n_livros=8).treinar(treino())


def test_completa_o_grupo_de_gosto(modelo):
    # leitor 7 leu fantasia 1 e 2: o que falta do grupo dele é o 3
    assert modelo.recomendar(7, n=1) == [3]
    # leitor 8 leu o 4: os próximos são 5 e 6, em qualquer ordem
    assert set(modelo.recomendar(8, n=2)) == {5, 6}


def test_nao_recomenda_o_que_ja_leu(modelo):
    assert not {1, 2} & set(modelo.recomendar(7, n=6))


def test_lote_igual_ao_individual(modelo):
    usuarios = [1, 4, 7, 8]
    assert modelo.recomendar_lote(usuarios, n=3) == {u: modelo.recomendar(u, n=3) for u in usuarios}


def test_leitor_novo_por_fold_in(modelo):
    recs = modelo.recomendar_para_livros([4, 5], n=1)
    assert recs == [6]


def test_fold_in_bate_com_o_fator_aprendido(modelo):
    # para um leitor do treino, projetar as notas dele dá o mesmo vetor que o SVD aprendeu
    notas = {1: 5, 2: 4, 3: 5}
    assert np.allclose(modelo.vetor_novo_leitor(notas), modelo.fatores_leitor_[1])


def test_centralizado_com_notas_iguais_fica_sem_vetor():
    # por isso a demo usa a versão sem centralização
    m = SVD(k=2, centralizar=True, n_livros=8).treinar(treino())
    assert np.allclose(m.vetor_novo_leitor({1: 5, 2: 5}), 0)


def test_resultado_reproduzivel():
    a = SVD(k=2, n_livros=8).treinar(treino())
    b = SVD(k=2, n_livros=8).treinar(treino())
    assert a.recomendar_lote([7, 8], 3) == b.recomendar_lote([7, 8], 3)


def test_nome_indica_a_variante():
    assert SVD(k=50).nome == "svd_k50"
    assert SVD(k=20, centralizar=True).nome == "svd_k20_centralizada"
