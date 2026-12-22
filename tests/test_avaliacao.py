"""Testes da régua (etapa 3), com casos pequenos calculados à mão."""

import math

import numpy as np
import pandas as pd
import pytest

from src import avaliacao as av
from src.modelos.base import Aleatorio, Modelo


# --- métricas -------------------------------------------------------------------

def test_precision_um_acerto_em_tres():
    assert av.precision_at_k([1, 2, 3], {2}, k=3) == pytest.approx(1 / 3)


def test_precision_olha_so_os_k_primeiros():
    # o acerto está na 4ª posição, fora do top 3
    assert av.precision_at_k([1, 2, 3, 9], {9}, k=3) == 0


def test_precision_divide_por_k_mesmo_com_lista_curta():
    # recomendar menos livros não pode inflar a precisão
    assert av.precision_at_k([2], {2}, k=3) == pytest.approx(1 / 3)


def test_recall_metade_dos_relevantes():
    assert av.recall_at_k([1, 2, 3], {2, 9}, k=3) == 0.5


def test_recall_sem_relevantes_e_nan():
    assert math.isnan(av.recall_at_k([1, 2, 3], set(), k=3))


def test_cobertura_conta_livros_distintos():
    # livros 1, 2 e 3 aparecem; catálogo de 10 -> 30%
    assert av.cobertura({1: [1, 2], 2: [2, 3]}, n_livros=10) == pytest.approx(0.3)


# --- separação treino e teste ---------------------------------------------------

def notas_ficticias(tamanhos):
    """Leitores 1, 2, ... com tamanhos[i] notas cada, intercalados no tempo."""
    linhas = []
    for u, n in enumerate(tamanhos, start=1):
        for j in range(n):
            linhas.append({"user_id": u, "book_id": 100 * u + j, "rating": 4, "momento": j * 10 + u})
    df = pd.DataFrame(linhas).sort_values("momento", ignore_index=True)
    df["ordem"] = np.arange(len(df))
    return df.drop(columns="momento")


def test_temporal_manda_as_ultimas_notas_para_o_teste():
    df = notas_ficticias([5, 19])
    treino, teste = av.separar_treino_teste(df, 0.2, modo="temporal")
    # leitor 1: 5 notas -> ceil(1) = 1 no teste, a mais recente (book 104)
    assert set(teste[teste.user_id == 1].book_id) == {104}
    # leitor 2: 19 notas -> ceil(3,8) = 4 no teste, as 4 últimas (215 a 218)
    assert set(teste[teste.user_id == 2].book_id) == {215, 216, 217, 218}
    # e tudo no teste é posterior a tudo no treino, para cada leitor
    for u in (1, 2):
        assert treino[treino.user_id == u].ordem.max() < teste[teste.user_id == u].ordem.min()


def test_leitor_com_uma_nota_fica_todo_no_treino():
    df = notas_ficticias([1, 5])
    treino, teste = av.separar_treino_teste(df, 0.2)
    assert 1 not in set(teste.user_id)
    assert 1 in set(treino.user_id)


def test_separacao_nao_perde_nem_repete_notas():
    df = notas_ficticias([3, 7, 19, 40])
    for modo in ("temporal", "aleatorio"):
        treino, teste = av.separar_treino_teste(df, 0.2, modo=modo)
        assert len(treino) + len(teste) == len(df)
        assert set(treino.index).isdisjoint(teste.index)


def test_aleatorio_e_reproduzivel_e_diferente_do_temporal():
    df = notas_ficticias([40, 40])
    _, t1 = av.separar_treino_teste(df, 0.2, modo="aleatorio", semente=7)
    _, t2 = av.separar_treino_teste(df, 0.2, modo="aleatorio", semente=7)
    _, tt = av.separar_treino_teste(df, 0.2, modo="temporal")
    assert t1.index.equals(t2.index)
    assert not t1.index.equals(tt.index)


def test_modo_invalido_da_erro():
    with pytest.raises(ValueError):
        av.separar_treino_teste(notas_ficticias([5]), modo="outro")


# --- interface dos modelos e avaliar() -------------------------------------------

class PorId(Modelo):
    """Modelo de brinquedo: livro de id maior tem pontuação maior."""
    nome = "por_id"

    def pontuar(self, user_id):
        return np.arange(self.n_livros + 1, dtype=float)


def test_recomendar_tira_livros_ja_lidos_no_treino():
    treino = pd.DataFrame({"user_id": [1, 1], "book_id": [10, 8], "rating": [5, 5]})
    m = PorId(n_livros=10).treinar(treino)
    assert m.recomendar(1, n=3) == [9, 7, 6]
    # leitor sem nada no treino recebe o ranking puro
    assert m.recomendar(2, n=3) == [10, 9, 8]


def test_avaliar_com_resultado_conhecido():
    treino = pd.DataFrame({"user_id": [1, 2], "book_id": [1, 1], "rating": [5, 5]})
    teste = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3],
        "book_id": [10, 3, 9, 2, 10],
        "rating":  [5, 4, 2, 5, 3],
    })
    m = PorId(n_livros=10).treinar(treino)
    r = av.avaliar(m, teste, k=2, nota_minima=4)
    # leitor 1: recebe [10, 9]; relevantes {10, 3} -> precision 1/2, recall 1/2
    # leitor 2: recebe [10, 9]; relevantes {2} (o 9 teve nota 2) -> 0 e 0
    # leitor 3: nenhum relevante (nota 3) -> fica de fora
    assert r["usuarios_avaliados"] == 2
    assert r["precision@2"] == pytest.approx(0.25)
    assert r["recall@2"] == pytest.approx(0.25)
    assert r["cobertura"] == pytest.approx(0.2)  # livros 10 e 9, de 10


def test_aleatorio_e_reproduzivel_por_leitor():
    m = Aleatorio(semente=1).treinar(pd.DataFrame({"user_id": [1], "book_id": [5], "rating": [4]}))
    assert m.recomendar(1, 10) == m.recomendar(1, 10)
    assert 5 not in m.recomendar(1, 10)


def test_registrar_resultado_substitui_linha_do_mesmo_modelo(tmp_path):
    arq = tmp_path / "metricas.csv"
    base = {"modelo": "x", "k": 10, "nota_minima": 4, "precision@10": 0.1}
    av.registrar_resultado(base, arq)
    av.registrar_resultado({**base, "precision@10": 0.2}, arq)
    av.registrar_resultado({**base, "modelo": "y"}, arq)
    df = pd.read_csv(arq)
    assert len(df) == 2
    assert df.loc[df.modelo == "x", "precision@10"].item() == pytest.approx(0.2)
