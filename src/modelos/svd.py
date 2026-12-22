"""Modelo 3: SVD (fatoração de matriz, filtragem colaborativa).

Ideia: a matriz leitores x livros (53 mil x 10 mil, 98,9% vazia) é
aproximada pelo produto de duas matrizes finas:

    R  ~  P x Q^T      P: leitores x k fatores    Q: livros x k fatores

Cada um dos k fatores é um "gosto latente" que o modelo descobre sozinho a
partir das notas (algo como "fantasia juvenil" ou "clássico do século XIX",
mas sem nome). A pontuação de um livro para um leitor é o produto dos dois
vetores: alta quando o leitor e o livro pesam nos mesmos fatores.

A fatoração usa `scipy.sparse.linalg.svds`, que trabalha direto na matriz
esparsa e calcula só os k maiores fatores.

Duas variantes, escolhidas na validação (ver PLANO.md):

- centralizar=True: antes de fatorar, subtrai a média de cada leitor, para que
  um 4 de quem dá 5 para tudo pese menos que um 4 de um leitor exigente. É o
  jeito clássico quando o objetivo é *prever a nota*;
- centralizar=False ("PureSVD"): fatora as notas cruas, com 0 onde o leitor
  não leu. Assim o modelo aprende também *o que* cada um lê, não só quanto
  gosta, o que costuma funcionar melhor quando o objetivo é montar uma lista
  de recomendações (Cremonesi, Koren e Turrin, 2010).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

from src.modelos.base import N_LIVROS, Modelo

FATORES = (20, 50, 100)


class SVD(Modelo):
    nome = "svd"

    def __init__(self, k: int = 50, centralizar: bool = False, semente: int = 42,
                 n_livros: int = N_LIVROS):
        super().__init__(n_livros)
        self.k = k
        self.centralizar = centralizar
        self.semente = semente
        self.nome = f"svd_k{k}" + ("_centralizada" if centralizar else "")

    def treinar(self, treino: pd.DataFrame) -> "SVD":
        super().treinar(treino)
        u = treino["user_id"].to_numpy()
        b = treino["book_id"].to_numpy()
        notas = treino["rating"].to_numpy(dtype=float)
        n_usuarios = int(u.max()) + 1

        if self.centralizar:
            media = np.zeros(n_usuarios)
            m = treino.groupby("user_id")["rating"].mean()
            media[m.index.to_numpy()] = m.to_numpy()
            notas = notas - media[u]

        matriz = sparse.csr_matrix((notas, (u, b)), shape=(n_usuarios, self.n_livros + 1))
        self.lidos_ = sparse.csr_matrix((np.ones(len(u), dtype=np.float32), (u, b)),
                                        shape=matriz.shape)

        # svds devolve U (leitores x k), s (k valores singulares) e Vt (k x livros).
        # O fator do leitor carrega os valores singulares: P = U * s, Q^T = Vt.
        # A semente fixa o vetor inicial do algoritmo, para o resultado ser reproduzível.
        k = min(self.k, min(matriz.shape) - 1)
        rng = np.random.default_rng(self.semente)
        U, s, Vt = svds(matriz, k=k, v0=rng.random(min(matriz.shape)))
        self.fatores_leitor_ = U * s
        self.fatores_livro_ = Vt  # k x livros
        return self

    # --- pontuação ---------------------------------------------------------------

    def _pontos(self, linhas: np.ndarray) -> np.ndarray:
        pontos = self.fatores_leitor_[linhas] @ self.fatores_livro_
        pontos[:, 0] = -np.inf
        return pontos

    def pontuar(self, user_id: int) -> np.ndarray:
        if user_id >= self.fatores_leitor_.shape[0]:  # leitor desconhecido
            return np.where(np.arange(self.n_livros + 1) == 0, -np.inf, 0.0)
        return self._pontos(np.array([user_id]))[0]

    def recomendar_lote(self, usuarios, n: int = 10, tamanho_bloco: int = 2000) -> dict[int, list[int]]:
        """Mesma regra de `recomendar`, calculando 2.000 leitores por vez."""
        usuarios = np.asarray(usuarios, dtype=int)
        resultado = {}
        for inicio in range(0, len(usuarios), tamanho_bloco):
            bloco = usuarios[inicio:inicio + tamanho_bloco]
            pontos = self._pontos(bloco)
            pontos[self.lidos_[bloco].nonzero()] = -np.inf
            resultado.update(self.top_n_bloco(pontos, bloco, n))
        return resultado

    # --- leitor novo (fold-in) -------------------------------------------------------

    def vetor_novo_leitor(self, notas: dict[int, float]) -> np.ndarray:
        """Projeta no espaço latente alguém que não estava no treino.

        Na fatoração, P = R x V (as notas do leitor vezes os fatores dos
        livros). Para um leitor novo, basta fazer a mesma conta com as notas
        dele, sem treinar de novo. É isso que deixa a demo responder na hora.
        """
        vetor = np.zeros(self.n_livros + 1)
        for livro, nota in notas.items():
            vetor[int(livro)] = nota
        if self.centralizar:
            dados_ = vetor[list(map(int, notas))]
            vetor[list(map(int, notas))] = dados_ - dados_.mean()
        return vetor @ self.fatores_livro_.T

    def recomendar_para_livros(self, book_ids, n: int = 10) -> list[int]:
        """Recomendações a partir de livros de que a pessoa gostou (fold-in).

        Cada livro escolhido entra com a mesma nota. Na versão sem
        centralização a escala não muda a ordem, então qualquer valor serve.
        Na versão centralizada, notas iguais viram todas zero depois de tirar a
        média, e o leitor fica sem vetor: é uma das razões para preferir a
        versão crua na demo.
        """
        escolhidos = [int(b) for b in book_ids]
        p = self.vetor_novo_leitor({b: 5.0 for b in escolhidos})
        if not np.any(p):  # nenhum livro escolhido tem notas no treino: sem vetor
            return []
        pontos = p @ self.fatores_livro_
        pontos[0] = -np.inf
        pontos[escolhidos] = -np.inf
        ordem = np.argsort(-pontos, kind="stable")[:n]
        return [int(i) for i in ordem if np.isfinite(pontos[i])]


# ---------------------------------------------------------------------------

def main() -> None:
    """Escolhe variante e número de fatores na validação e avalia no teste."""
    from src import avaliacao as av
    from src.dados import RAIZ, carregar_livros, carregar_ratings
    from src.modelos.conteudo import EXEMPLOS, _achar_livro

    ratings, livros = carregar_ratings(), carregar_livros()
    treino, teste = av.separar_treino_teste(ratings)
    treino_val, validacao = av.separar_treino_teste(treino)

    print("Validação (variante e número de fatores):")
    linhas = []
    for centralizar in (True, False):
        for k in FATORES:
            modelo = SVD(k=k, centralizar=centralizar).treinar(treino_val)
            r = av.avaliar(modelo, validacao) | {"fatores": k, "centralizar": centralizar}
            linhas.append(r)
            print(f"  {r['modelo']:<22} precision@10 {r['precision@10']:.4f}  "
                  f"recall@10 {r['recall@10']:.4f}  cobertura {r['cobertura']:.4f}", flush=True)
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(RAIZ / "resultados" / "validacao_svd.csv", index=False, float_format="%.4f")
    melhor = tabela.loc[tabela["precision@10"].idxmax()]
    k, centralizar = int(melhor["fatores"]), bool(melhor["centralizar"])
    print(f"Escolhido: k={k}, centralizar={centralizar}")

    modelo = SVD(k=k, centralizar=centralizar).treinar(treino)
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
            print(f"  {i}. {titulo[rec]}")


if __name__ == "__main__":
    main()
