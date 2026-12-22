"""Modelo 1: popularidade (a linha de base).

Recomenda para todo mundo a mesma lista de livros "bons e conhecidos", tirando
só o que cada leitor já leu. Não é personalizado: qualquer modelo que queira
ser útil precisa vencê-lo.

A EDA mostrou que ordenar só pela quantidade de notas é um critério ruim
(Crepúsculo é o 4º mais avaliado, com média 3,21). Por isso há três critérios,
e a escolha é feita num conjunto de validação (ver PLANO.md):

- "contagem": número de notas do livro (o critério ingênuo, para comparação);
- "positivos": número de notas 4 ou 5, ou seja, quantas pessoas gostaram.
  Junta quantidade e qualidade numa conta só;
- "media_bayesiana": média das notas "puxada" para a média geral quando o
  livro tem poucas notas (a mesma ideia do ranking do IMDb):

      pontuacao = (v / (v + m)) * media_do_livro + (m / (v + m)) * media_geral

  v é o número de notas do livro e m é quantas notas "valem" a opinião da
  média geral. Com poucas notas, o livro fica perto da média geral; com
  muitas, vale a média dele. Isso impede que um livro com 10 notas 5 passe
  na frente de um com 10 mil notas 4,5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.modelos.base import N_LIVROS, Modelo

CRITERIOS = ("contagem", "positivos", "media_bayesiana")


class Popularidade(Modelo):
    nome = "popularidade"

    def __init__(self, criterio: str = "positivos", m: float | None = None,
                 nota_positiva: int = 4, n_livros: int = N_LIVROS):
        """
        criterio: um de CRITERIOS.
        m: peso da média geral na média bayesiana. None usa a mediana do
           número de notas por livro, um valor comum para essa fórmula.
        nota_positiva: a partir de qual nota uma avaliação conta como "gostou"
           (mesmo corte de relevância da régua).
        """
        super().__init__(n_livros)
        if criterio not in CRITERIOS:
            raise ValueError(f"criterio deve ser um de {CRITERIOS}")
        self.criterio = criterio
        self.m = m
        self.nota_positiva = nota_positiva
        self.nome = f"popularidade_{criterio}"
        self.pontos_: np.ndarray | None = None

    def treinar(self, treino: pd.DataFrame) -> "Popularidade":
        super().treinar(treino)
        por_livro = treino.groupby("book_id")["rating"]
        contagem = por_livro.size()

        if self.criterio == "contagem":
            serie = contagem.astype(float)
        elif self.criterio == "positivos":
            serie = (treino["rating"] >= self.nota_positiva).groupby(treino["book_id"]).sum().astype(float)
        else:
            media = por_livro.mean()
            media_geral = treino["rating"].mean()
            m = float(contagem.median()) if self.m is None else float(self.m)
            self.m_usado_ = m
            serie = (contagem / (contagem + m)) * media + (m / (contagem + m)) * media_geral

        # vetor indexado por book_id; livro sem nenhuma nota no treino fica com -inf
        # (nunca é recomendado, porque o modelo não sabe nada sobre ele)
        pontos = np.full(self.n_livros + 1, -np.inf)
        pontos[serie.index.to_numpy()] = serie.to_numpy()
        self.pontos_ = pontos
        return self

    def pontuar(self, user_id: int) -> np.ndarray:
        # a mesma pontuação para todos os leitores: é isso que "não personalizado" quer dizer
        return self.pontos_

    def recomendar_para_livros(self, book_ids, n: int = 10) -> list[int]:
        """Para alguém de fora do treino: o ranking geral, sem os livros escolhidos.

        Mesma interface do conteúdo e do SVD, para a demo tratar os três igual.
        A escolha não muda nada além de tirar esses livros: o modelo não é
        personalizado.
        """
        escolhidos = {int(b) for b in book_ids}
        return [b for b in self.ranking(n + len(escolhidos)) if b not in escolhidos][:n]

    def ranking(self, n: int = 10) -> list[int]:
        """Os n livros do topo, sem tirar nada (útil para inspecionar o modelo)."""
        ordem = np.argsort(-self.pontos_, kind="stable")
        return [int(i) for i in ordem[:n] if np.isfinite(self.pontos_[i])]


# ---------------------------------------------------------------------------

def main() -> None:
    """Escolhe o critério na validação e avalia o escolhido no teste.

    A escolha olha só a validação (um pedaço do treino separado do mesmo jeito
    temporal); o teste é usado uma única vez, no fim, com o critério já fixado.
    """
    from src import avaliacao as av
    from src.dados import RAIZ, carregar_livros, carregar_ratings

    ratings = carregar_ratings()
    titulos = carregar_livros().set_index("book_id")["title"]
    treino, teste = av.separar_treino_teste(ratings)
    treino_val, validacao = av.separar_treino_teste(treino)

    print("Validação (escolha do critério):")
    linhas = []
    for criterio in CRITERIOS:
        modelo = Popularidade(criterio).treinar(treino_val)
        r = av.avaliar(modelo, validacao)
        linhas.append(r)
        print(f"  {criterio:<16} precision@10 {r['precision@10']:.4f}  recall@10 {r['recall@10']:.4f}  cobertura {r['cobertura']:.4f}")
    tabela = pd.DataFrame(linhas)
    destino = RAIZ / "resultados" / "validacao_popularidade.csv"
    destino.parent.mkdir(exist_ok=True)
    tabela.to_csv(destino, index=False, float_format="%.4f")

    escolhido = tabela.loc[tabela["precision@10"].idxmax(), "modelo"].removeprefix("popularidade_")
    print(f"\nEscolhido: {escolhido}")

    modelo = Popularidade(escolhido).treinar(treino)
    print("Topo do ranking:")
    for i, livro in enumerate(modelo.ranking(10), start=1):
        print(f"  {i:>2}. {titulos[livro]}")

    resultado = av.avaliar(modelo, teste)
    av.registrar_resultado(resultado)
    print(f"\nTeste: precision@10 {resultado['precision@10']:.4f}  recall@10 {resultado['recall@10']:.4f}  cobertura {resultado['cobertura']:.4f}")
    print("registrado em resultados/metricas.csv")


if __name__ == "__main__":
    main()
