"""Interface comum dos modelos de recomendação.

Todo modelo do projeto herda de `Modelo` e implementa dois métodos:

- `treinar(treino)`: aprende a partir das notas de treino;
- `pontuar(user_id)`: dá uma pontuação para cada um dos livros do catálogo.

A classe base cuida do resto, igual para todos: tirar os livros que o leitor
já avaliou no treino e pegar os n de maior pontuação. Assim nenhum modelo
"trapaceia" recomendando um livro que a pessoa já leu, e a comparação da
etapa 7 é justa.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_LIVROS = 10_000  # book_id vai de 1 a 10.000


class Modelo:
    """Classe base. Os modelos concretos sobrescrevem `treinar` e `pontuar`."""

    nome = "base"

    def __init__(self, n_livros: int = N_LIVROS):
        self.n_livros = n_livros
        self._lidos: dict[int, np.ndarray] = {}

    # --- o que cada modelo implementa -----------------------------------------

    def treinar(self, treino: pd.DataFrame) -> "Modelo":
        """Guarda os livros já lidos por leitor. Modelos filhos chamam super()."""
        self._lidos = {
            int(u): grupo.to_numpy()
            for u, grupo in treino.groupby("user_id")["book_id"]
        }
        return self

    def pontuar(self, user_id: int) -> np.ndarray:
        """Vetor de tamanho n_livros + 1; a posição i é a pontuação do book_id i.

        A posição 0 não é usada (não existe book_id 0) e fica com -inf.
        """
        raise NotImplementedError

    # --- igual para todos -----------------------------------------------------

    def recomendar(self, user_id: int, n: int = 10) -> list[int]:
        """Os n livros de maior pontuação que o leitor ainda não avaliou no treino."""
        pontos = self.pontuar(user_id).astype(float, copy=True)
        pontos[0] = -np.inf
        lidos = self._lidos.get(int(user_id))
        if lidos is not None:
            pontos[lidos] = -np.inf
        # argpartition acha os n maiores sem ordenar os 10.000 inteiros (mais rápido);
        # depois só esses n são ordenados.
        n = min(n, len(pontos) - 1)
        candidatos = np.argpartition(-pontos, n)[:n]
        candidatos = candidatos[np.argsort(-pontos[candidatos], kind="stable")]
        return [int(i) for i in candidatos if np.isfinite(pontos[i])]

    def recomendar_lote(self, usuarios, n: int = 10) -> dict[int, list[int]]:
        """Recomendações para vários leitores. Modelos podem acelerar sobrescrevendo."""
        return {int(u): self.recomendar(u, n) for u in usuarios}

    @staticmethod
    def top_n_bloco(pontos: np.ndarray, usuarios, n: int) -> dict[int, list[int]]:
        """Os n maiores de cada linha de uma matriz leitores x livros.

        Ajuda para os modelos que calculam vários leitores de uma vez: quem
        chama já deve ter posto -inf nos livros lidos e no book_id 0. Faz a
        mesma conta de `recomendar` (argpartition e depois ordenação estável),
        só que para a matriz inteira.
        """
        n = min(n, pontos.shape[1] - 1)
        topo = np.argpartition(-pontos, n, axis=1)[:, :n]
        valores = np.take_along_axis(pontos, topo, axis=1)
        topo = np.take_along_axis(topo, np.argsort(-valores, axis=1, kind="stable"), axis=1)
        return {
            int(u): [int(i) for i in topo[linha] if np.isfinite(pontos[linha, i])]
            for linha, u in enumerate(usuarios)
        }


class Aleatorio(Modelo):
    """Recomenda livros ao acaso. Não é um modelo de verdade: serve para checar
    a régua. Qualquer modelo útil precisa ficar bem acima dele."""

    nome = "aleatorio"

    def __init__(self, semente: int = 42, n_livros: int = 10_000):
        super().__init__(n_livros)
        self.semente = semente

    def pontuar(self, user_id: int) -> np.ndarray:
        # semente por leitor: o mesmo leitor recebe sempre a mesma lista
        rng = np.random.default_rng([self.semente, int(user_id)])
        return rng.random(self.n_livros + 1)
