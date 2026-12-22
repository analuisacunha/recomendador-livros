"""Testes da etapa 1: carga, junção das tags e limpezas.

Rodam nas amostras de data/sample/ (rápidas e versionadas no git) e num
mini dataset montado à mão, onde dá para saber exatamente o resultado certo.
"""

import pandas as pd
import pytest

from src import dados

AMOSTRA = dados.PASTA_AMOSTRA


# --- amostras -----------------------------------------------------------------

def test_amostra_existe():
    for nome in dados.ARQUIVOS:
        assert (AMOSTRA / nome).exists(), f"falta {nome}; rode python -m src.dados --amostras"


def test_carregar_tudo_devolve_cinco_tabelas_com_tipos():
    t = dados.carregar_tudo(AMOSTRA)
    assert set(t) == {"ratings", "livros", "tags", "book_tags", "quero_ler"}
    assert t["ratings"]["rating"].dtype == "int8"
    assert t["ratings"]["book_id"].dtype == "int16"
    # isbn como texto, sem notação científica
    assert t["livros"]["isbn"].dtype == "string"


def test_ordem_preserva_a_sequencia_do_arquivo():
    r = dados.carregar_ratings(AMOSTRA)
    assert r["ordem"].is_monotonic_increasing
    assert r["ordem"].is_unique


def test_nenhum_livro_perde_as_tags_na_juncao():
    q = dados.checar_qualidade(AMOSTRA, completo=False)
    assert q["livros_sem_tags_apos_juncao"] == 0
    assert q["ratings_livro_sem_metadado"] == 0
    assert q["ratings_pares_duplicados"] == 0


# --- mini dataset feito à mão -------------------------------------------------

@pytest.fixture
def mini(tmp_path):
    """Dois livros, com uma contagem negativa e um par livro e tag repetido."""
    pd.DataFrame({
        "book_id": [1, 2], "goodreads_book_id": [500, 900],
        "best_book_id": [500, 900], "work_id": [1, 2], "isbn": ["0439023483", "x"],
        "isbn13": ["9780439023481", "y"], "original_publication_year": [2008, None],
        "language_code": ["eng", None], "title": ["A", "B"],
    }).to_csv(tmp_path / "books.csv", index=False)
    pd.DataFrame({
        "goodreads_book_id": [500, 500, 500, 900, 900],
        "tag_id":            [10,  10,  11,  10,  12],
        "count":             [70,  69,  -1,  5,   3],
    }).to_csv(tmp_path / "book_tags.csv", index=False)
    pd.DataFrame({"tag_id": [10, 11, 12], "tag_name": ["fantasy", "null", "to-read"]}).to_csv(
        tmp_path / "tags.csv", index=False)
    return tmp_path


def test_juncao_troca_goodreads_id_por_book_id(mini):
    bt = dados.carregar_book_tags(mini)
    assert set(bt["book_id"]) == {1, 2}
    assert "goodreads_book_id" not in bt.columns


def test_contagem_negativa_e_descartada(mini):
    bt = dados.carregar_book_tags(mini)
    assert not ((bt["book_id"] == 1) & (bt["tag_id"] == 11)).any()


def test_par_repetido_fica_com_a_maior_contagem(mini):
    bt = dados.carregar_book_tags(mini)
    linha = bt[(bt["book_id"] == 1) & (bt["tag_id"] == 10)]
    assert len(linha) == 1
    assert linha["count"].iloc[0] == 70


def test_isbn_mantem_zero_a_esquerda(mini):
    assert dados.carregar_livros(mini)["isbn"].iloc[0] == "0439023483"


def test_tag_chamada_null_nao_vira_vazio(mini):
    assert "null" in set(dados.carregar_tags(mini)["tag_name"])
