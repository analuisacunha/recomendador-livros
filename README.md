# Recomendador de livros

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-concluído-brightgreen)

Sistema de recomendação de livros que compara três abordagens (popularidade,
conteúdo por tags e fatoração de matriz) sobre 6 milhões de avaliações reais,
medindo qual recomenda melhor e para quem.

## Sumário

- [Sobre o projeto](#sobre-o-projeto)
- [Objetivo](#objetivo)
- [Funcionalidades](#funcionalidades)
- [Fontes de dados](#fontes-de-dados)
- [Pipeline](#pipeline)
- [Principais insights](#principais-insights)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Tecnologias](#tecnologias)
- [Licença](#licença)

## Sobre o projeto

Projeto de portfólio em ciência de dados. A ideia é construir um recomendador
do zero, com uma régua de avaliação definida antes dos modelos, para responder
com números se a personalização compensa em relação a sugerir os livros mais
populares. O passo a passo está em [PLANO.md](PLANO.md).

## Objetivo

- Um modelo personalizado recomenda melhor do que simplesmente sugerir os livros mais populares?
- Usar só o conteúdo (tags dos livros) basta, ou o histórico de notas de outros leitores faz diferença?
- Para quais leitores cada abordagem funciona melhor ou pior (quem avaliou poucos livros, quem lê gêneros de nicho)?

## Funcionalidades

- **Três modelos comparáveis:** popularidade (linha de base), conteúdo por tags (TF-IDF e similaridade de cosseno) e SVD (filtragem colaborativa).
- **Leitor novo sem treinar de novo:** conteúdo e SVD recomendam a partir de uma lista de livros escolhidos (fold-in no SVD).
- **Avaliação padronizada:** separação temporal por leitor (as últimas 20% notas de cada um vão para o teste), com precision@10, recall@10 (relevante = nota 4 ou 5) e cobertura do catálogo.
- **Demo em Streamlit:** você escolhe de 3 a 10 livros de que gostou e vê as recomendações dos três modelos lado a lado, com capa, autor, ano e nota média. A escolha fica na URL (`?livros=2,7,28`), então dá para compartilhar um exemplo.

![Demo em Streamlit](resultados/demo.png)

## Fontes de dados

| Fonte | Descrição |
| --- | --- |
| [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) - `ratings.csv` | cerca de 6 milhões de notas (1 a 5) de 53.424 usuários para 10.000 livros (69 MB) |
| goodbooks-10k - `books.csv` | metadados: título, autores, ano, nota média, capa |
| goodbooks-10k - `book_tags.csv` e `tags.csv` | tags e estantes atribuídas pelos leitores (gênero, tema etc.) |
| goodbooks-10k - `to_read.csv` | cerca de 1 milhão de pares usuário e livro marcados como "quero ler" |

Os dados brutos não ficam no repositório: um script baixa os arquivos para
`data/raw/`. Licença dos dados: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), por Zygmunt Zając.

## Pipeline

```
goodbooks-10k (CSVs)
        ↓
 Download e checagem de qualidade
        ↓
 Exploração (EDA)
        ↓
 Separação temporal treino/teste por leitor
        ↓
 Popularidade | Conteúdo por tags | SVD
        ↓
 Avaliação (precision@10, recall@10, cobertura)
        ↓
 Demo em Streamlit
```

**Decisões técnicas relevantes:**

- A régua de avaliação é construída antes dos modelos, para que todos sejam medidos do mesmo jeito.
- Split temporal em vez de aleatório: o modelo aprende com as notas mais antigas de cada leitor e tenta prever as mais recentes, como aconteceria em uso real. Um modelo aleatório serve de piso (precision@10 = 0,0016).
- Popularidade = quantas pessoas deram 4 ou 5 ao livro. O critério foi escolhido numa validação separada do teste, contra a contagem simples e a média bayesiana.
- Conteúdo: tags de ruído e tags raras saem, sinônimos se juntam, e o TF usa log para que a tag mais marcada de um livro não engula as outras (escolhido na validação).
- SVD com `scipy.sparse.linalg.svds` em vez de `scikit-surprise`, que precisa de compilador e costuma falhar no Windows.
- SVD sobre as notas cruas (PureSVD), não centralizadas: na validação acertou 0,065 contra 0,043, porque os zeros guardam *o que* cada leitor costuma ler. Número de fatores (100) também escolhido na validação.
- As tags usam um id de livro diferente do usado nas notas; a junção passa por `books.csv` e nenhum dos 10.000 livros perde as tags.
- O `ratings.csv` está em ordem cronológica, mas sem data. A carga guarda essa posição numa coluna `ordem`, para permitir um split temporal.
- Limpeza das tags: 6 contagens negativas descartadas e 8 pares livro e tag repetidos reduzidos à maior contagem.

## Principais insights

Comparação no teste ([notebook 02](notebooks/02_resultados.ipynb)), com 53.303 leitores, split temporal e relevante = nota 4 ou 5:

| Modelo | precision@10 | recall@10 | cobertura do catálogo |
| --- | --- | --- | --- |
| aleatório | 0,002 | 0,001 | 100% |
| popularidade | 0,041 | 0,027 | 0,6% (60 livros) |
| conteúdo por tags | 0,044 | 0,030 | 71% |
| **SVD** | **0,066** | **0,044** | 17% |

![Comparação dos modelos](resultados/comparacao_modelos.png)

- **Personalizar compensa, com o modelo certo.** O SVD acerta 59% mais que a popularidade (os intervalos de confiança de 95% não se encostam) e usa 28 vezes mais livros do catálogo.
- **Só conteúdo não basta para acertar, mas traz variedade.** As tags empatam com a popularidade em acerto, porém cobrem 71% do catálogo.
- **Cada modelo tem seu público.** A popularidade só vai bem com quem lê muito e lê o que todo mundo lê; com leitores de nicho ou com pouco histórico, o conteúdo acerta o dobro dela. O SVD é o melhor em todos os grupos, mas perde força com quem tem até 60 notas.

![Precisão por tipo de leitor](resultados/precisao_por_segmento.png)

- **A vantagem do SVD não depende do corte de relevância.** Com "só nota 5", ele continua na frente, enquanto conteúdo e popularidade trocam de lugar.
- **Parte do acerto vem de apostas seguras.** 55% das recomendações do SVD são de autores que o leitor já leu, como o próximo volume de uma série.

### Limitações

- Um único corte temporal; o intervalo de confiança mede a variação entre leitores, não entre cortes.
- O arquivo é cronológico, mas não tem data, então não dá para separar períodos reais.
- O dataset já vem filtrado (10 mil livros mais populares, leitores com 19 notas ou mais): não há leitor novo de verdade nem cauda longa real.
- As métricas medem "acertar o que a pessoa leu depois", não "recomendar algo que ela teria amado e nunca encontrou".

### Da exploração dos dados

[Notebook 01](notebooks/01_exploracao.ipynb):

- 69% das notas são 4 ou 5 (provavelmente porque as pessoas avaliam mais o que terminaram e gostaram), o que torna "acertar um livro bem avaliado" uma tarefa fácil demais se o corte de relevância for baixo.
- 10% dos livros concentram 53% das notas, então recomendar os mais populares já acerta bastante; por isso a avaliação também mede cobertura do catálogo.
- Das 30 tags mais comuns, só 4 descrevem o livro; as outras são estantes pessoais como `to-read`, `owned` e `kindle`.
- A nota média dos leitores varia de 3,63 a 4,22 na metade central. Centralizar as notas por leitor parecia o caminho para o SVD, mas na validação a versão com notas cruas acertou bem mais (ver Pipeline).

## Estrutura do repositório

```
recomendador-livros/
├── app/
│   └── app.py        # demo em Streamlit
├── data/
│   ├── raw/          # CSVs baixados (fora do git)
│   ├── processed/    # arquivos gerados (fora do git)
│   └── sample/       # recorte de 10 leitores para os testes (no git)
├── notebooks/
│   ├── 01_exploracao.ipynb  # EDA: notas, cauda longa, esparsidade, tags
│   └── 02_resultados.ipynb  # comparação dos modelos, segmentos, limitações
├── resultados/
│   ├── metricas.csv                  # resultado de cada modelo no teste
│   ├── comparacao_modelos.png        # gráficos gerados pelo notebook 02
│   ├── precisao_por_segmento.png
│   ├── demo.png                      # print da demo
│   ├── validacao_popularidade.csv    # escolha do critério de popularidade
│   ├── validacao_conteudo.csv        # escolha do TF do modelo de conteúdo
│   └── validacao_svd.csv             # escolha da variante e do número de fatores do SVD
├── src/
│   ├── dados.py      # download, carga, junção das tags e checagens
│   ├── avaliacao.py  # separação treino/teste e métricas
│   ├── tags.py       # regra de tags de ruído e sinônimos
│   ├── demo.py       # gera os artefatos da demo e responde às recomendações
│   └── modelos/
│       ├── base.py         # interface comum dos modelos e modelo aleatório
│       ├── popularidade.py # modelo 1: linha de base
│       ├── conteudo.py     # modelo 2: TF-IDF das tags e similaridade de cosseno
│       └── svd.py          # modelo 3: fatoração de matriz (PureSVD) e fold-in
├── tests/            # testes de dados, métricas, modelos e demo (pytest)
├── CLAUDE.md         # instruções para quem for programar com IA
├── LICENSE
├── PLANO.md          # plano em etapas
├── pyproject.toml    # configuração do pytest
├── requirements.txt  # dependências com versões fixas
└── README.md
```

## Como executar

Pré-requisito: Python 3.12 ou mais novo (testado com 3.14).

```bash
git clone https://github.com/analuisacunha/recomendador-livros.git
cd recomendador-livros

# criar e ativar o ambiente virtual
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash)
# source .venv/bin/activate     # Linux/macOS

# instalar as dependências
pip install -r requirements.txt

# baixar os dados (~100 MB) para data/raw/ e rodar as checagens de qualidade
python -m src.dados

# conferir a régua de avaliação (separa treino/teste e avalia o modelo aleatório)
python -m src.avaliacao

# treinar e avaliar a popularidade (escolhe o critério na validação)
python -m src.modelos.popularidade

# treinar e avaliar o modelo de conteúdo, com três exemplos legíveis (cerca de 2 minutos)
python -m src.modelos.conteudo

# treinar e avaliar o SVD, com os mesmos três exemplos (cerca de 1 minuto)
python -m src.modelos.svd

# rodar os testes (usam as amostras pequenas de data/sample/)
pytest
```

### Demo

```bash
# uma vez: treina os três modelos com todas as notas e salva em data/processed/demo/ (~17 MB, menos de 1 minuto)
python -m src.demo

# abrir a demo no navegador (http://localhost:8501)
streamlit run app/app.py
```

> O download só baixa os arquivos que ainda não existem. `python -m src.dados --amostras` regera as amostras.

## Tecnologias

- Python
- pandas, NumPy, SciPy
- scikit-learn
- Matplotlib, Jupyter
- pytest
- Streamlit

## Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
Os dados do goodbooks-10k seguem a licença CC BY-SA 4.0 do autor original.
