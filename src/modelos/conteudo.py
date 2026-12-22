"""Modelo 2: conteúdo por tags.

Recomenda pelo que os livros *são*, sem usar as notas de outros leitores:

1. cada livro vira um vetor de tags com pesos TF-IDF. O TF (frequência) é
   quantas pessoas puseram a tag no livro; o IDF dá peso baixo a tags que
   estão em quase todos os livros (`fiction` está em 91% deles) e peso alto a
   tags mais específicas (`steampunk`);
2. o perfil do leitor é a média dos vetores dos livros que ele avaliou com
   4 ou 5 no treino;
3. a pontuação de cada livro é a similaridade de cosseno entre o perfil e o
   vetor do livro: quanto mais as tags se parecem, maior.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from src.modelos.base import N_LIVROS, Modelo
from src.tags import MIN_LIVROS, tags_de_conteudo


class Conteudo(Modelo):
    nome = "conteudo_tags"

    def __init__(self, book_tags: pd.DataFrame, nota_positiva: int = 4,
                 sublinear_tf: bool = True, min_livros: int = MIN_LIVROS,
                 n_livros: int = N_LIVROS):
        """
        book_tags: tabela de `dados.carregar_book_tags()` (chave book_id).
        sublinear_tf: usa 1 + log(contagem) em vez da contagem crua. As
            contagens vão de 1 a mais de 100 mil; sem o log, a tag mais
            marcada de um livro engole todas as outras.
        """
        super().__init__(n_livros)
        self.book_tags = book_tags
        self.nota_positiva = nota_positiva
        self.sublinear_tf = sublinear_tf
        self.min_livros = min_livros

    # --- vetores dos livros -----------------------------------------------------

    def _matriz_livros(self) -> sparse.csr_matrix:
        """Matriz livros x tags, linhas normalizadas (norma 1).

        Com as linhas normalizadas, o produto escalar entre dois vetores já é o
        cosseno, o que deixa a pontuação uma simples multiplicação de matrizes.
        """
        bt = tags_de_conteudo(self.book_tags, self.min_livros)
        self.vocabulario_ = np.array(sorted(bt["tag_name"].unique()))
        coluna = pd.Series(np.arange(len(self.vocabulario_)), index=self.vocabulario_)
        contagens = sparse.csr_matrix(
            (bt["count"].to_numpy(dtype=float), (bt["book_id"].to_numpy(), coluna[bt["tag_name"]].to_numpy())),
            shape=(self.n_livros + 1, len(self.vocabulario_)),
        )
        tfidf = TfidfTransformer(sublinear_tf=self.sublinear_tf, norm="l2")
        return sparse.csr_matrix(tfidf.fit_transform(contagens))

    # --- treino ------------------------------------------------------------------

    def treinar(self, treino: pd.DataFrame) -> "Conteudo":
        super().treinar(treino)
        self.itens_ = self._matriz_livros()
        # livro sem nenhuma tag de conteúdo não tem como ser comparado: nunca é recomendado
        self.sem_tags_ = np.diff(self.itens_.indptr) == 0

        n_usuarios = int(treino["user_id"].max()) + 1
        u = treino["user_id"].to_numpy()
        b = treino["book_id"].to_numpy()
        # matriz leitores x livros com 1 onde o leitor leu (para tirar os lidos)
        self.lidos_ = sparse.csr_matrix((np.ones(len(u), dtype=np.float32), (u, b)),
                                        shape=(n_usuarios, self.n_livros + 1))

        # quais livros entram no perfil: os de nota 4 ou 5. Leitor que não deu
        # nenhuma nota alta no treino usa todos os livros que leu, para não
        # ficar com perfil vazio.
        gostou = treino["rating"].to_numpy() >= self.nota_positiva
        tem_positivo = np.zeros(n_usuarios, dtype=bool)
        tem_positivo[u[gostou]] = True
        usa = gostou | ~tem_positivo[u]
        selecao = sparse.csr_matrix((np.ones(usa.sum()), (u[usa], b[usa])),
                                    shape=(n_usuarios, self.n_livros + 1))
        # média dos vetores = (seleção normalizada por linha) x itens
        self.perfis_ = sparse.csr_matrix(normalize(selecao, norm="l1") @ self.itens_)
        return self

    # --- pontuação ---------------------------------------------------------------

    def _pontos(self, linhas: np.ndarray) -> np.ndarray:
        """Cosseno entre os perfis dessas linhas e todos os livros (denso)."""
        perfis = normalize(self.perfis_[linhas])
        pontos = (perfis @ self.itens_.T).toarray()
        pontos[:, self.sem_tags_] = -np.inf
        return pontos

    def pontuar(self, user_id: int) -> np.ndarray:
        if user_id >= self.perfis_.shape[0]:  # leitor desconhecido: sem perfil
            return np.where(self.sem_tags_, -np.inf, 0.0)
        return self._pontos(np.array([user_id]))[0]

    def recomendar_lote(self, usuarios, n: int = 10, tamanho_bloco: int = 2000) -> dict[int, list[int]]:
        """Versão em bloco de `recomendar`: mesma regra, muito mais rápida.

        Calcula a pontuação de 2.000 leitores por vez numa multiplicação de
        matrizes, em vez de um por um. O resultado é o mesmo da classe base
        (o teste `test_lote_igual_ao_individual` confere).
        """
        usuarios = np.asarray(usuarios, dtype=int)
        resultado = {}
        for inicio in range(0, len(usuarios), tamanho_bloco):
            bloco = usuarios[inicio:inicio + tamanho_bloco]
            pontos = self._pontos(bloco)
            pontos[:, 0] = -np.inf
            pontos[self.lidos_[bloco].nonzero()] = -np.inf
            resultado.update(self.top_n_bloco(pontos, bloco, n))
        return resultado

    def recomendar_para_livros(self, book_ids, n: int = 10) -> list[int]:
        """Recomendações para alguém de fora do treino, a partir de livros de que gostou.

        É o caso da demo: a pessoa escolhe alguns livros e o perfil dela é a
        média dos vetores desses livros, como no treino. Os livros escolhidos
        não voltam na lista.
        """
        escolhidos = np.asarray(list(book_ids), dtype=int)
        perfil = normalize(sparse.csr_matrix(self.itens_[escolhidos].mean(axis=0)))
        if perfil.nnz == 0:  # nenhum dos livros escolhidos tem tag de conteúdo
            return []
        pontos = (perfil @ self.itens_.T).toarray().ravel()
        pontos[self.sem_tags_] = -np.inf
        pontos[escolhidos] = -np.inf
        ordem = np.argsort(-pontos, kind="stable")[:n]
        return [int(i) for i in ordem if np.isfinite(pontos[i])]

    # --- inspeção ----------------------------------------------------------------

    def tags_principais(self, book_id: int, n: int = 5) -> list[str]:
        """As tags de maior peso de um livro, para explicar recomendações."""
        linha = self.itens_[book_id].toarray().ravel()
        return [str(self.vocabulario_[i]) for i in np.argsort(-linha)[:n] if linha[i] > 0]


# ---------------------------------------------------------------------------

EXEMPLOS = {
    "fantasia juvenil": ["Harry Potter and the Sorcerer's Stone", "The Hobbit", "The Lightning Thief"],
    "suspense": ["Gone Girl", "The Girl with the Dragon Tattoo", "The Da Vinci Code"],
    "clássicos ingleses": ["Pride and Prejudice", "Jane Eyre", "Wuthering Heights"],
}


def _achar_livro(livros: pd.DataFrame, titulo: str) -> int:
    """book_id do livro mais avaliado cujo título começa com `titulo`."""
    achados = livros[livros["title"].str.startswith(titulo, na=False)]
    if achados.empty:
        raise KeyError(titulo)
    return int(achados.sort_values("ratings_count", ascending=False)["book_id"].iloc[0])


def main() -> None:
    """Escolhe o TF na validação, avalia no teste e mostra exemplos legíveis."""
    from src import avaliacao as av
    from src.dados import RAIZ, carregar_book_tags, carregar_livros, carregar_ratings

    ratings, book_tags, livros = carregar_ratings(), carregar_book_tags(), carregar_livros()
    treino, teste = av.separar_treino_teste(ratings)
    treino_val, validacao = av.separar_treino_teste(treino)

    print("Validação (TF cru ou com log):")
    linhas = []
    for sublinear in (True, False):
        modelo = Conteudo(book_tags, sublinear_tf=sublinear).treinar(treino_val)
        r = av.avaliar(modelo, validacao) | {"sublinear_tf": sublinear}
        linhas.append(r)
        print(f"  sublinear_tf={sublinear!s:<5} precision@10 {r['precision@10']:.4f}  "
              f"recall@10 {r['recall@10']:.4f}  cobertura {r['cobertura']:.4f}")
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(RAIZ / "resultados" / "validacao_conteudo.csv", index=False, float_format="%.4f")
    sublinear = bool(tabela.loc[tabela["precision@10"].idxmax(), "sublinear_tf"])
    print(f"Escolhido: sublinear_tf={sublinear}")

    modelo = Conteudo(book_tags, sublinear_tf=sublinear).treinar(treino)
    resultado = av.avaliar(modelo, teste)
    av.registrar_resultado(resultado)
    print(f"\nTeste: precision@10 {resultado['precision@10']:.4f}  recall@10 {resultado['recall@10']:.4f}  "
          f"cobertura {resultado['cobertura']:.4f}")
    print("registrado em resultados/metricas.csv")

    titulo = livros.set_index("book_id")["title"]
    for nome, lista in EXEMPLOS.items():
        ids = [_achar_livro(livros, t) for t in lista]
        print(f"\nQuem gostou de ({nome}): " + "; ".join(titulo[i] for i in ids))
        for i, rec in enumerate(modelo.recomendar_para_livros(ids, 5), start=1):
            print(f"  {i}. {titulo[rec]}  [{', '.join(modelo.tags_principais(rec, 3))}]")


if __name__ == "__main__":
    main()
