"""Testes da lógica da demo (etapa 8), com artefatos gerados da amostra pequena.

A interface em Streamlit só exibe o que `Recomendador` devolve; os casos
estranhos (nenhum livro, um livro só, id inválido) são tratados aqui.
"""

import pytest

from src import dados
from src.demo import NOMES, Recomendador, gerar_artefatos


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("demo")
    gerar_artefatos(pasta, origem=dados.PASTA_AMOSTRA, min_livros=1)
    return Recomendador(pasta)


@pytest.fixture(scope="module")
def tres_livros(rec):
    # três livros conhecidos da amostra: os mais avaliados
    return rec.catalogo.index[:3].tolist()


def test_os_tres_modelos_respondem(rec, tres_livros):
    resultado = rec.recomendar(tres_livros, n=5)
    assert set(resultado) == set(NOMES)
    for nome, lista in resultado.items():
        assert len(lista) == 5, nome


def test_nunca_recomenda_um_livro_escolhido(rec, tres_livros):
    for lista in rec.recomendar(tres_livros, n=10).values():
        assert not set(lista) & set(tres_livros)


def test_um_livro_so_funciona(rec, tres_livros):
    for lista in rec.recomendar(tres_livros[:1], n=3).values():
        assert len(lista) == 3


def test_nenhum_livro_devolve_listas_vazias(rec):
    assert rec.recomendar([], n=5) == {nome: [] for nome in NOMES}


def test_id_fora_do_catalogo_e_ignorado(rec, tres_livros):
    assert rec.recomendar([999_999], n=5) == {nome: [] for nome in NOMES}
    assert rec.recomendar(tres_livros + [999_999], n=5) == rec.recomendar(tres_livros, n=5)


def test_artefatos_nao_guardam_dados_de_leitores(rec):
    # a demo só atende leitores novos; o que é de leitor do treino fica de fora
    assert rec.modelos["svd"].fatores_leitor_ is None
    assert rec.modelos["conteudo"].perfis_ is None
    assert all(m._lidos == {} for m in rec.modelos.values())


def test_rotulo_tem_titulo_e_autor(rec, tres_livros):
    linha = rec.catalogo.loc[tres_livros[0]]
    rotulo = rec.rotulo(tres_livros[0])
    assert linha["title"] in rotulo and str(linha["authors"]).split(",")[0] in rotulo
