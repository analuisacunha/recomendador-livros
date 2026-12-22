# Recomendador de livros

Projeto de portfólio (dados/IA): recomendador com o dataset goodbooks-10k,
comparando popularidade, conteúdo por tags e SVD. Repositório público no
futuro, então nada de dado bruto, segredo ou arquivo grande no git.

As regras de trabalho com a Ana estão no `CLAUDE.md` da pasta `Jogos Universos`
e valem aqui também.

## Como trabalhar neste projeto

- **Uma etapa por sessão.** O plano está em `PLANO.md`. Leia antes de começar e faça só a etapa pedida.
- O que for de outra etapa vai para "Pendências" no `PLANO.md`, não vira código.
- No fim da etapa: marque o status na tabela de andamento, registre decisões em "Decisões" e pare (o que foi feito, como conferir, o que ficou simplificado ou incerto).
- Decisões com mais de um caminho razoável (ex.: split aleatório ou temporal): mostre as opções antes de escolher.
- O `README.md` segue o template de README da Ana; mantenha as seções dele ao atualizar.

## Convenções

- Código, comentários, nomes de funções e notebooks em português, explicando o porquê.
- Dados brutos em `data/raw/`, gerados em `data/processed/`, os dois fora do git.
- Todo modelo herda de `src/modelos/base.py:Modelo` e implementa `treinar` e `pontuar`; não reimplemente a exclusão de livros lidos.
- Avalie sempre com `src/avaliacao.py` (`separar_treino_teste` temporal, `avaliar`, `registrar_resultado`).
- Métricas de cada modelo vão para `resultados/metricas.csv`.
- A regra de tags de ruído e os sinônimos ficam em `src/tags.py`; notebook e modelos importam de lá.
- Escolha de critério ou hiperparâmetro: só na validação (treino separado de novo), nunca no teste.
- Semente aleatória fixa em tudo que for sorteado, para os resultados serem reproduzíveis.

## Ambiente

- Python 3.14, venv em `.venv` (fora do git).
- A Ana usa Git Bash no Windows: comandos no formato bash (`source .venv/Scripts/activate`).
- Dados: `python -m src.dados` baixa e checa; carregue sempre por `src/dados.py` (`carregar_tudo`), nunca lendo os CSVs direto.
- Dependências com versão fixa em `requirements.txt`; ao adicionar uma, fixe a versão.
- `ratings.csv` tem 6 milhões de linhas: para testes, use as amostras de `data/sample/`.
