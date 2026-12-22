"""Lógica da demo, separada da interface para poder ser testada sem Streamlit.

Dois papéis:

1. `gerar_artefatos()`: treina os três modelos com **todas** as notas (na demo
   não há teste a proteger) e salva uma versão enxuta em
   `data/processed/demo/`. "Enxuta" quer dizer sem o que só serve para leitores
   do treino (fatores de 53 mil leitores, listas de lidos, perfis), porque a
   demo só atende leitores novos. Assim a app abre em poucos segundos em vez
   de treinar tudo de novo.

2. `Recomendador`: carrega esses artefatos e responde "gostei destes livros,
   o que mais eu leria?" com os três modelos.

Uso: python -m src.demo
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from src.dados import PASTA_RAW, RAIZ, carregar_book_tags, carregar_livros, carregar_ratings
from src.modelos.conteudo import Conteudo
from src.modelos.popularidade import Popularidade
from src.modelos.svd import SVD

PASTA_DEMO = RAIZ / "data" / "processed" / "demo"

# Mesma configuração escolhida na validação (etapas 4 a 6)
NOMES = {"popularidade": "Popularidade", "conteudo": "Conteúdo por tags", "svd": "SVD"}

COLUNAS_CATALOGO = ["book_id", "title", "authors", "original_publication_year",
                    "average_rating", "ratings_count", "image_url", "small_image_url"]


def _enxugar(modelo, atributos: list[str]):
    """Tira do modelo o que a demo não usa, para o arquivo ficar pequeno."""
    for nome in atributos:
        if hasattr(modelo, nome):
            setattr(modelo, nome, None)
    modelo._lidos = {}
    return modelo


def gerar_artefatos(destino: Path = PASTA_DEMO, origem: Path = PASTA_RAW, min_livros: int | None = None) -> None:
    """Treina com todas as notas de `origem` e salva os modelos enxutos em `destino`.

    `min_livros` só existe para os testes, que usam a amostra pequena (lá
    quase nenhuma tag aparece em 10 livros).
    """
    destino.mkdir(parents=True, exist_ok=True)
    ratings = carregar_ratings(origem)
    book_tags = carregar_book_tags(origem)
    livros = carregar_livros(origem)
    extra = {} if min_livros is None else {"min_livros": min_livros}

    print("treinando popularidade...", flush=True)
    pop = _enxugar(Popularidade("positivos").treinar(ratings), [])
    print("treinando conteúdo...", flush=True)
    cont = _enxugar(Conteudo(book_tags, **extra).treinar(ratings), ["book_tags", "perfis_", "lidos_"])
    print("treinando SVD...", flush=True)
    k = 100 if len(ratings) > 100_000 else 5  # a amostra dos testes é pequena demais para 100 fatores
    svd = _enxugar(SVD(k=k).treinar(ratings), ["fatores_leitor_", "lidos_"])

    with open(destino / "modelos.pkl", "wb") as arquivo:
        pickle.dump({"popularidade": pop, "conteudo": cont, "svd": svd}, arquivo)

    # catálogo ordenado por popularidade: a busca mostra primeiro os livros mais conhecidos
    catalogo = livros[COLUNAS_CATALOGO].sort_values("ratings_count", ascending=False)
    catalogo.to_csv(destino / "catalogo.csv", index=False)

    tamanho = sum(f.stat().st_size for f in destino.iterdir()) / 1e6
    print(f"artefatos salvos em {destino} ({tamanho:.0f} MB)")


class Recomendador:
    """O que a app usa: carrega os artefatos e recomenda para livros escolhidos."""

    def __init__(self, pasta: Path = PASTA_DEMO):
        arquivo = pasta / "modelos.pkl"
        if not arquivo.exists():
            raise FileNotFoundError(
                f"{arquivo} não existe. Gere os artefatos com: python -m src.demo"
            )
        with open(arquivo, "rb") as f:
            self.modelos = pickle.load(f)
        self.catalogo = pd.read_csv(pasta / "catalogo.csv").set_index("book_id", drop=False)

    def rotulo(self, book_id: int) -> str:
        """Texto da opção na busca: título e primeiro autor."""
        linha = self.catalogo.loc[book_id]
        return f"{linha['title']} ({str(linha['authors']).split(',')[0]})"

    def recomendar(self, book_ids, n: int = 5) -> dict[str, list[int]]:
        """Recomendações dos três modelos para quem gostou de `book_ids`.

        Nenhum modelo devolve um livro escolhido. Ids fora do catálogo são
        ignorados. Lista vazia de entrada devolve listas vazias.
        """
        escolhidos = [int(b) for b in book_ids if int(b) in self.catalogo.index]
        if not escolhidos:
            return {nome: [] for nome in NOMES}
        return {nome: modelo.recomendar_para_livros(escolhidos, n) for nome, modelo in self.modelos.items()}

    def detalhes(self, book_ids) -> pd.DataFrame:
        return self.catalogo.loc[list(book_ids)]


if __name__ == "__main__":
    gerar_artefatos()
