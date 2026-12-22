"""A régua: separação treino e teste e métricas de recomendação.

Construída antes dos modelos para que todos sejam medidos exatamente do mesmo
jeito. Os modelos seguem a interface de `src/modelos/base.py`.

Decisões (ver PLANO.md):
- separação por leitor: cada leitor tem uma parte das notas no treino e outra
  no teste, então o modelo sempre conhece um pouco de quem está avaliando;
- "relevante" = nota no teste maior ou igual a `nota_minima`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.modelos.base import N_LIVROS, Modelo

FRACAO_TESTE = 0.2
SEMENTE = 42
NOTA_MINIMA = 4


# ---------------------------------------------------------------------------
# Separação treino e teste
# ---------------------------------------------------------------------------

def separar_treino_teste(
    ratings: pd.DataFrame,
    fracao_teste: float = FRACAO_TESTE,
    modo: str = "temporal",
    semente: int = SEMENTE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa as notas de cada leitor em treino e teste.

    modo="temporal": vão para o teste as últimas notas de cada leitor (pela
        coluna `ordem`, que guarda a ordem cronológica do arquivo). Simula o
        uso real: prever o que a pessoa vai ler depois.
    modo="aleatorio": as notas do teste são sorteadas, com semente fixa.

    Cada leitor manda ceil(n * fracao_teste) notas para o teste, ou seja,
    pelo menos 1, e sempre deixa pelo menos 1 no treino.

    Também serve para criar um conjunto de validação: basta separar de novo
    o próprio treino (a etapa 6 usa isso para escolher hiperparâmetros sem
    olhar o teste).
    """
    if modo not in {"temporal", "aleatorio"}:
        raise ValueError(f"modo deve ser 'temporal' ou 'aleatorio', não {modo!r}")
    if not 0 < fracao_teste < 1:
        raise ValueError("fracao_teste deve estar entre 0 e 1")

    df = ratings
    if modo == "temporal":
        chave = df["ordem"].to_numpy()
    else:
        chave = np.random.default_rng(semente).random(len(df))

    # posição de cada nota dentro do leitor, contando do fim (0 = mais recente
    # ou, no modo aleatório, a primeira sorteada)
    ordem_linhas = np.lexsort((-chave, df["user_id"].to_numpy()))
    ordenado = df.iloc[ordem_linhas]
    posicao = ordenado.groupby("user_id", sort=False).cumcount().to_numpy()
    tamanho = ordenado.groupby("user_id", sort=False)["user_id"].transform("size").to_numpy()

    n_teste = np.minimum(np.ceil(tamanho * fracao_teste - 1e-9), tamanho - 1)
    vai_para_teste = posicao < n_teste

    teste = ordenado[vai_para_teste]
    treino = ordenado[~vai_para_teste]
    # volta para a ordem original, para o resultado não depender da ordenação interna
    return treino.sort_index(), teste.sort_index()


# ---------------------------------------------------------------------------
# Métricas (por leitor)
# ---------------------------------------------------------------------------

def precision_at_k(recomendados: list[int], relevantes: set[int], k: int) -> float:
    """Dos k primeiros recomendados, que fração era relevante.

    Divide sempre por k, mesmo se o modelo devolveu menos de k livros:
    recomendar menos não pode ser vantagem.
    """
    if k <= 0:
        raise ValueError("k deve ser positivo")
    acertos = sum(1 for livro in recomendados[:k] if livro in relevantes)
    return acertos / k


def recall_at_k(recomendados: list[int], relevantes: set[int], k: int) -> float:
    """Dos livros relevantes do leitor, que fração apareceu nos k primeiros.

    Leitor sem nenhum relevante no teste não tem recall definido: devolve nan,
    e `avaliar` deixa esse leitor de fora da média.
    """
    if not relevantes:
        return float("nan")
    acertos = sum(1 for livro in recomendados[:k] if livro in relevantes)
    return acertos / len(relevantes)


def cobertura(recomendacoes: dict[int, list[int]], n_livros: int = N_LIVROS, k: int | None = None) -> float:
    """Fração do catálogo que aparece em pelo menos uma lista de recomendação.

    Um modelo que recomenda sempre os mesmos best-sellers tem cobertura baixa,
    mesmo que acerte bastante. A EDA mostrou que isso importa aqui (10% dos
    livros concentram 53% das notas).
    """
    vistos = set()
    for lista in recomendacoes.values():
        vistos.update(lista[:k] if k else lista)
    return len(vistos) / n_livros


# ---------------------------------------------------------------------------
# Avaliação de um modelo
# ---------------------------------------------------------------------------

def relevantes_por_usuario(teste: pd.DataFrame, nota_minima: int = NOTA_MINIMA) -> dict[int, set[int]]:
    """Para cada leitor do teste, o conjunto de livros com nota >= nota_minima."""
    bons = teste[teste["rating"] >= nota_minima]
    return {int(u): set(g.tolist()) for u, g in bons.groupby("user_id")["book_id"]}


def avaliar(
    modelo: Modelo,
    teste: pd.DataFrame,
    k: int = 10,
    nota_minima: int = NOTA_MINIMA,
    n_usuarios: int | None = None,
    semente: int = SEMENTE,
) -> dict[str, float | int | str]:
    """Mede um modelo já treinado no conjunto de teste.

    Só entram leitores com pelo menos um livro relevante no teste (sem
    relevante não há o que acertar). `n_usuarios` sorteia um subconjunto de
    leitores, com semente fixa, para rodar mais rápido durante o
    desenvolvimento; para o resultado oficial use todos (None).
    """
    relevantes = relevantes_por_usuario(teste, nota_minima)
    usuarios = np.array(sorted(relevantes))
    total_elegiveis = len(usuarios)
    if n_usuarios is not None and n_usuarios < len(usuarios):
        usuarios = np.sort(np.random.default_rng(semente).choice(usuarios, n_usuarios, replace=False))

    recs = modelo.recomendar_lote(usuarios, k)
    precisoes = [precision_at_k(recs[u], relevantes[u], k) for u in recs]
    recalls = [recall_at_k(recs[u], relevantes[u], k) for u in recs]

    return {
        "modelo": modelo.nome,
        "k": k,
        "nota_minima": nota_minima,
        f"precision@{k}": float(np.mean(precisoes)),
        f"recall@{k}": float(np.nanmean(recalls)),
        "cobertura": cobertura(recs, modelo.n_livros, k),
        "usuarios_avaliados": len(recs),
        "usuarios_elegiveis": total_elegiveis,
    }


def registrar_resultado(resultado: dict, caminho="resultados/metricas.csv") -> pd.DataFrame:
    """Acrescenta uma linha em resultados/metricas.csv (cria o arquivo se não existir).

    Se já houver uma linha do mesmo modelo com os mesmos k e nota_minima, ela é
    substituída, para rodar de novo não duplicar resultados.
    """
    from pathlib import Path

    from src.dados import RAIZ

    caminho = Path(caminho)
    if not caminho.is_absolute():
        caminho = RAIZ / caminho
    caminho.parent.mkdir(parents=True, exist_ok=True)
    nova = pd.DataFrame([resultado])
    if caminho.exists():
        atual = pd.read_csv(caminho)
        mesma = (
            (atual["modelo"] == resultado["modelo"])
            & (atual["k"] == resultado["k"])
            & (atual["nota_minima"] == resultado["nota_minima"])
        )
        nova = pd.concat([atual[~mesma], nova], ignore_index=True)
    nova.to_csv(caminho, index=False, float_format="%.4f")
    return nova


# ---------------------------------------------------------------------------

def main() -> None:
    """Confere a régua no dataset completo: separa, mostra os números e avalia
    o modelo aleatório, que serve de piso para todos os outros."""
    from src.dados import carregar_ratings
    from src.modelos.base import Aleatorio

    ratings = carregar_ratings()
    treino, teste = separar_treino_teste(ratings)
    print(f"treino: {len(treino):,} notas | teste: {len(teste):,} notas ({len(teste) / len(ratings):.1%})".replace(",", "."))
    relevantes = (teste["rating"] >= NOTA_MINIMA).groupby(teste["user_id"]).sum()
    print(f"relevantes por leitor no teste: mediana {relevantes.median():.0f}, mínimo {relevantes.min()}")

    resultado = avaliar(Aleatorio().treinar(treino), teste)
    print("\nmodelo aleatório:")
    for chave, valor in resultado.items():
        print(f"  {chave:<20} {valor:.4f}" if isinstance(valor, float) else f"  {chave:<20} {valor}")
    registrar_resultado(resultado)
    print("\nregistrado em resultados/metricas.csv")


if __name__ == "__main__":
    main()
