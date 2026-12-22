# Plano - Recomendador de livros

Plano dividido em etapas pequenas. **Cada etapa é uma sessão separada**, e
cada sessão termina num PARE: a Ana confere, e só então a próxima começa.

## Regras para quem for executar uma etapa

1. Leia este arquivo e o `CLAUDE.md` do projeto (criado na etapa 0) antes de começar.
2. Faça **só** a etapa pedida. O que for de outra etapa vira anotação em "Pendências", não código.
3. No fim da etapa, pare e diga: o que foi feito, como conferir e o que ficou simplificado ou incerto.
4. Marque a etapa como concluída na tabela de andamento e registre decisões tomadas em "Decisões".
5. Nada de commit na `main` sem aprovação da Ana.
6. O `README.md` segue o template de README da Ana (o mesmo para todos os projetos). Ao preencher uma seção, mantenha a estrutura do template.

## Andamento

| Etapa | Nome | Status |
|---|---|---|
| 0 | Ambiente e esqueleto | concluída (2026-12-11) |
| 1 | Download e checagem dos dados | concluída (2026-12-11) |
| 2 | Exploração dos dados (EDA) | concluída (2026-12-11) |
| 3 | Separação treino e teste e métricas | concluída (2026-12-12) |
| 4 | Modelo 1: popularidade | concluída (2026-12-12) |
| 5 | Modelo 2: conteúdo por tags | concluída (2026-12-12) |
| 6 | Modelo 3: SVD | concluída (2026-12-12) |
| 7 | Comparação e análise dos resultados | concluída (2026-12-12) |
| 8 | Demo em Streamlit | concluída (2026-12-12) |
| 9 | README final e publicação | concluída (2026-12-22) |

Ordem: 0 a 3 são a base e precisam vir nessa sequência. 4, 5 e 6 dependem da 3,
mas não uma da outra. 7 depende de 4, 5 e 6. 8 depende de 7 (usa os modelos já
avaliados). 9 fecha tudo.

---

## Etapa 0 - Ambiente e esqueleto

**Objetivo:** deixar o projeto pronto para receber código, sem nenhuma análise ainda.

**Entregáveis**
- Pastas `data/raw/`, `data/processed/`, `notebooks/`, `src/`, `tests/`, `app/` (com `.gitkeep` onde estiverem vazias).
- `requirements.txt` com versões fixas: pandas, numpy, scipy, scikit-learn, matplotlib, jupyter, pytest, streamlit.
- `CLAUDE.md` do projeto: aponta para este plano, repete a regra "uma etapa por sessão" e as convenções (português, explicar o porquê).
- README reescrito no template da Ana, com a seção "Como executar": criar o venv, instalar dependências, rodar testes.
- Linha do projeto no `CLAUDE.md` da raiz de `Jogos Universos`.

**Pronto quando:** `python -m venv .venv`, `pip install -r requirements.txt` e `pytest` rodam sem erro (pytest sem testes ainda é aceitável).

**Fora do escopo:** baixar dados, escrever qualquer modelo.

---

## Etapa 1 - Download e checagem dos dados

**Objetivo:** ter os dados em disco, carregados de um jeito único e confiável.

**Entregáveis**
- `src/dados.py` com:
  - função que baixa os CSVs do repositório goodbooks-10k para `data/raw/` (só baixa se ainda não existir);
  - funções de carga com tipos definidos (ids como inteiros, nota como inteiro pequeno).
- Checagens de qualidade, com o resultado anotado em "Decisões":
  - duplicatas de par usuário e livro em `ratings.csv`;
  - ids fora do intervalo esperado (livros 1 a 10.000, usuários 1 a 53.424);
  - **chave das tags**: `book_tags.csv` usa `goodreads_book_id`, enquanto `ratings.csv` usa `book_id`. A ligação passa por `books.csv`. Confirmar que nenhum livro se perde nessa junção.
- `data/sample/` com amostras pequenas (poucas centenas de linhas) para testes rápidos.

**Pronto quando:** uma chamada carrega as cinco tabelas, as checagens imprimem um resumo e os números batem com o README do dataset (cerca de 6 milhões de notas, 10 mil livros).

**Fora do escopo:** gráficos e análise.

---

## Etapa 2 - Exploração dos dados (EDA)

**Objetivo:** entender os dados antes de modelar, e tirar daí decisões concretas para as etapas seguintes.

**Entregáveis**
- `notebooks/01_exploracao.ipynb` com:
  - distribuição das notas (quantas de cada valor de 1 a 5);
  - notas por usuário e por livro (cauda longa: poucos livros concentram muitas notas?);
  - esparsidade da matriz usuário por livro (percentual preenchido);
  - livros mais populares e mais bem avaliados;
  - tags mais frequentes e quais são "ruído" (ex.: `to-read`, `favorites`, `owned`, `books-i-own`), que não descrevem o conteúdo.
- Um bloco final "O que isso muda no plano", com no máximo cinco conclusões.

**Pronto quando:** o notebook roda de cima a baixo sem erro e as conclusões viram itens em "Decisões" (ex.: lista de tags a descartar, limite mínimo de notas por usuário).

**Fora do escopo:** qualquer modelo.

---

## Etapa 3 - Separação treino e teste e métricas

**Objetivo:** construir a régua antes dos modelos, para que todos sejam medidos do mesmo jeito.

**Entregáveis**
- `src/avaliacao.py` com:
  - separação **por usuário**: para cada leitor, uma parte das notas vai para teste (proposta inicial: 20%, com semente fixa);
  - filtro de usuários com poucas notas (limite vindo da etapa 2);
  - `precision_at_k` e `recall_at_k`, com "relevante" = nota 4 ou 5 no teste;
  - função `avaliar(modelo, k=10)` que recebe qualquer modelo com a mesma interface e devolve as métricas.
- Interface comum dos modelos, por exemplo `treinar(treino)` e `recomendar(usuario, n)`, excluindo livros que o usuário já avaliou no treino.
- `tests/test_avaliacao.py` com casos feitos à mão (ex.: 3 recomendações, 1 acerto, precision@3 = 1/3).

**Decisão a tomar nesta etapa:** split aleatório ou temporal. O `ratings.csv` vem ordenado por tempo, mas sem data; esconder as últimas notas de cada usuário é mais realista. Mostrar as duas opções para a Ana antes de escolher.

**Pronto quando:** os testes passam e as métricas batem com os casos calculados à mão.

**Fora do escopo:** modelos reais (um modelo "aleatório" de teste é permitido para checar a régua).

---

## Etapa 4 - Modelo 1: popularidade

**Objetivo:** criar a linha de base que os outros modelos precisam vencer.

**Entregáveis**
- `src/modelos/popularidade.py`: ranking dos livros por um critério que combine quantidade e qualidade das notas (ex.: média ponderada que puxa para a média geral livros com poucas notas). Explicar a escolha.
- Primeira linha da tabela de resultados (precision@10 e recall@10) registrada em `resultados/metricas.csv`.

**Pronto quando:** `avaliar(popularidade)` roda no conjunto completo e o resultado está registrado.

**Fora do escopo:** ajuste fino.

---

## Etapa 5 - Modelo 2: conteúdo por tags

**Objetivo:** recomendar a partir do que os livros são, sem depender das notas de outros leitores.

**Entregáveis**
- `src/modelos/conteudo.py`:
  - matriz livro por tag com TF-IDF, usando os pesos (`count`) de `book_tags.csv` e descartando as tags de ruído da etapa 2;
  - perfil do leitor = média dos vetores dos livros que ele avaliou com 4 ou 5;
  - recomendação por similaridade de cosseno entre o perfil e os livros.
- Resultado registrado em `resultados/metricas.csv`.
- Três exemplos legíveis: "quem gostou de X, Y e Z recebe..." para checar se faz sentido.

**Pronto quando:** avaliação registrada e os exemplos passam no "teste do bom senso".

**Fora do escopo:** combinar com outros modelos (híbrido fica para depois, se der).

---

## Etapa 6 - Modelo 3: SVD

**Objetivo:** filtragem colaborativa por fatoração de matriz.

**Entregáveis**
- `src/modelos/svd.py` com fatoração da matriz esparsa de notas (proposta: `scipy.sparse.linalg.svds` ou `TruncatedSVD` do scikit-learn, que instalam fácil no Windows; o `scikit-surprise` exige compilador e costuma dar problema).
- Centralização das notas (subtrair a média do usuário) antes de fatorar, explicando por quê.
- Teste rápido de 2 ou 3 valores de número de fatores (ex.: 20, 50, 100), escolhendo pelo resultado num conjunto de validação, **não** no teste.
- Função para usuário novo (fold-in): projetar no espaço latente alguém que não estava no treino. É isso que a demo vai usar.
- Resultado registrado em `resultados/metricas.csv`.

**Pronto quando:** avaliação registrada e o fold-in funciona para uma lista de livros inventada.

**Fora do escopo:** ALS, redes neurais, busca extensa de hiperparâmetros.

---

## Etapa 7 - Comparação e análise dos resultados

**Objetivo:** transformar os números em conclusões que um recrutador entenda em um minuto.

**Entregáveis**
- `notebooks/02_resultados.ipynb` com:
  - tabela e gráfico comparando os três modelos em precision@10 e recall@10;
  - resultado por segmento de leitor (poucas notas x muitas notas);
  - cobertura do catálogo: quantos livros diferentes cada modelo chega a recomendar (popularidade tende a recomendar sempre os mesmos);
  - exemplos lado a lado para o mesmo leitor.
- Seção "Resultados" e "Limitações" do README preenchidas.

**Pronto quando:** as três perguntas do README têm resposta com número.

**Fora do escopo:** novos modelos.

---

## Etapa 8 - Demo em Streamlit

**Objetivo:** uma interface simples para mostrar o projeto funcionando.

**Entregáveis**
- `app/app.py`:
  - busca de livros pelo título, escolha de 3 a 10 livros;
  - recomendações dos três modelos em colunas lado a lado, com título, autor e capa (a URL da imagem está em `books.csv`);
  - texto curto explicando cada modelo.
- Script que gera os artefatos leves que a demo carrega (matrizes já treinadas), para a app abrir rápido.
- Instrução de como rodar no README e um print da tela.

**Pronto quando:** `streamlit run app/app.py` abre, a escolha de livros gera recomendações dos três modelos e nada quebra com escolhas estranhas (um livro só, livros sem tags).

**Fora do escopo:** login, deploy pago, o gancho dos universos (v2).

---

## Etapa 9 - README final e publicação

**Objetivo:** deixar o repositório pronto para o portfólio.

**Entregáveis**
- README revisado: perguntas, resultados com gráfico, limitações, como rodar, print da demo.
- Conferência de que nenhum dado bruto ou arquivo grande entrou no git.
- Criação do repositório no GitHub e push, **com aprovação da Ana**.
- Opcional: deploy no Streamlit Community Cloud, se os artefatos couberem.

**Pronto quando:** o repositório público abre, o README conta a história sozinho e quem clonar consegue rodar seguindo as instruções.

---

## v2 (não fazer agora)

- "Qual universo da Ana você leria": mapear tags de gênero para os universos de ficção e mostrar na demo.
- Modelo híbrido (conteúdo + SVD).
- Usar `to_read.csv` como sinal extra de interesse.

## Decisões

_Registre aqui cada decisão tomada durante as etapas, com a data._

- 2026-12-11: interface em Streamlit entra nesta versão; o gancho dos universos fica para a v2.
- 2026-12-11: README segue o template de README da Ana (vale para todos os projetos).
- 2026-12-11 (etapa 0): Python 3.14, o mesmo já instalado para o Ecos da Colônia. As versões fixadas exigem Python 3.12 ou mais novo.
- 2026-12-11 (etapa 0): `requests` entrou no requirements para o download da etapa 1.
- 2026-12-11 (etapa 1): resultado das checagens no dataset completo: 5.976.479 notas, 53.424 usuários, 10.000 livros, nenhum par usuário e livro duplicado, todas as notas entre 1 e 5, ids contínuos como o README do dataset promete. Mínimo de 19 notas por usuário (média 112).
- 2026-12-11 (etapa 1): o `ratings.csv` está em ordem cronológica global (usuários intercalados), sem data. A carga adiciona a coluna `ordem` com a posição original.
- 2026-12-11 (etapa 1): `book_tags.csv` tem 6 contagens negativas (-1), descartadas, e 8 pares livro e tag repetidos com contagens iguais ou quase iguais, reduzidos à maior. Com isso ficam 999.898 linhas, e todos os 10.000 livros mantêm as tags depois da junção por `books.csv`.
- 2026-12-11 (etapa 1): ISBNs lidos como texto (como número perdiam zeros e viravam notação científica); tags lidas sem converter "null" e "nan" em vazio.
- 2026-12-11 (etapa 1): amostras em `data/sample/` com 10 leitores sorteados (semente 42), 942 notas e as 10 tags mais fortes de cada livro, cerca de 470 KB, versionadas no git para os testes.
- 2026-12-11 (etapa 2): sem filtro mínimo de notas por leitor: o dataset já vem com 19 a 200 notas por leitor (mediana 111).
- 2026-12-11 (etapa 2): a popularidade da etapa 4 vai ser ponderada por nota, não só por quantidade (Crepúsculo é o 4º mais avaliado, com média 3,21).
- 2026-12-11 (etapa 2): tags de ruído definidas por regra (estado de leitura, posse, formato, ano, avaliação pessoal, listas, sites): 3.721 das 34.250 tags. Para o modelo de conteúdo, usar só tags de conteúdo presentes em pelo menos 10 livros (4.844 tags).
- 2026-12-11 (etapa 2): o SVD centraliza as notas pela média de cada leitor (as médias vão de 3,63 a 4,22 na metade central).
- 2026-12-12 (etapa 3, escolha da Ana): split **temporal** por leitor, com as últimas 20% notas de cada um no teste, e relevante = **nota 4 ou 5**.
- 2026-12-12 (etapa 3): cada leitor manda ceil(20% das notas) para o teste, ou seja, pelo menos 1, e sempre deixa pelo menos 1 no treino. Resultado: 4.759.759 notas no treino e 1.216.720 no teste (20,4%); todo livro do teste aparece no treino.
- 2026-12-12 (etapa 3): 121 leitores não têm nenhum livro com nota 4 ou 5 no teste e ficam fora das médias (não há o que acertar). Sobram 53.303 leitores avaliados.
- 2026-12-12 (etapa 3): precision@k divide sempre por k, mesmo se o modelo devolver menos livros; recall@k divide pelo total de relevantes do leitor. Além delas, a régua mede **cobertura** (fração do catálogo que aparece em alguma lista).
- 2026-12-12 (etapa 3): interface dos modelos em `src/modelos/base.py`: cada modelo implementa `treinar(treino)` e `pontuar(user_id)` (uma nota para cada livro); a classe base faz `recomendar` e já tira os livros lidos no treino, igual para todos.
- 2026-12-12 (etapa 3): modelo aleatório como piso: precision@10 = 0,0016, recall@10 = 0,0010, cobertura 100%. Bate com a conta esperada (16 relevantes em ~9.900 livros não lidos dá ~0,0016).
- 2026-12-12 (etapa 4): três critérios de popularidade comparados na **validação** (o treino separado de novo, do mesmo jeito temporal), sem olhar o teste: contagem de notas (precision@10 0,0360), **contagem de notas 4 ou 5** (0,0403) e média bayesiana com m = mediana das contagens (0,0084). Escolhido: contagem de notas 4 ou 5, que junta quantidade e qualidade numa conta só. Tabela em `resultados/validacao_popularidade.csv`.
- 2026-12-12 (etapa 4): a média bayesiana perdeu feio porque, com m = 143, livros com poucas notas e média alta (box sets de Harry Potter, Calvin e Haroldo) sobem para o topo, e pouca gente os lê. Com m = 2000 ela chega a 0,0347, ainda abaixo; ajuste fino ficou fora do escopo.
- 2026-12-12 (etapa 4): resultado no teste: precision@10 = 0,0413 (26 vezes o aleatório), recall@10 = 0,0268, cobertura 0,6% (60 livros diferentes para 53 mil leitores).
- 2026-12-12 (etapa 5): a regra de tags de ruído saiu do notebook para `src/tags.py`, e o notebook 01 passou a importá-la. Além da regra, 20 sinônimos são unidos (ex.: `ya` vira `young-adult`, somando as contagens) e tags em menos de 10 livros saem. Sobram 4.824 tags de conteúdo; todos os 10.000 livros mantêm pelo menos uma.
- 2026-12-12 (etapa 5): perfil do leitor = média dos vetores TF-IDF dos livros com nota 4 ou 5 no treino. Leitor sem nenhuma nota alta usa todos os livros que leu, para não ficar com perfil vazio. Livro sem tag de conteúdo nunca é recomendado.
- 2026-12-12 (etapa 5): TF com log (`sublinear_tf`) escolhido na validação: precision@10 0,0414 contra 0,0189 com a contagem crua. Sem o log, a tag mais marcada de cada livro (contagens chegam a 100 mil) engole as outras. Tabela em `resultados/validacao_conteudo.csv`.
- 2026-12-12 (etapa 5): resultado no teste: precision@10 = 0,0438 (um pouco acima da popularidade, 0,0413), recall@10 = 0,0302 e cobertura de 71% do catálogo (contra 0,6% da popularidade).
- 2026-12-12 (etapa 5): `recomendar_lote` do conteúdo calcula 2.000 leitores por vez com matrizes; um teste garante que dá o mesmo resultado que `recomendar` um por um. A avaliação completa leva uns 40 segundos.
- 2026-12-12 (etapa 6): **mudança em relação ao plano.** O plano previa centralizar as notas pela média do leitor. Na validação, a versão centralizada ficou entre 0,040 e 0,043 de precision@10, quase igual à popularidade, enquanto a versão com notas cruas ("PureSVD", 0 onde o leitor não leu) chegou a 0,065. O motivo: centralizar ensina o modelo a prever *quanto* a pessoa vai gostar, mas para montar uma lista importa também *o que* ela costuma ler, e essa informação está nos zeros que a versão crua mantém. Tabela em `resultados/validacao_svd.csv`.
- 2026-12-12 (etapa 6): número de fatores escolhido na validação entre 20, 50 e 100: **k = 100** (0,0650, contra 0,0638 com 50).
- 2026-12-12 (etapa 6): fatoração com `scipy.sparse.linalg.svds` e vetor inicial com semente fixa, para o resultado ser reproduzível. Treina em poucos segundos.
- 2026-12-12 (etapa 6): leitor novo por fold-in: o vetor dele é as notas vezes os fatores dos livros (a mesma conta que o SVD faz no treino), sem treinar de novo. Um teste confere que o fold-in de um leitor do treino devolve o mesmo vetor aprendido. Na versão centralizada, notas iguais viram zero e o fold-in não funciona, mais um motivo para a versão crua.
- 2026-12-12 (etapa 6): resultado no teste: precision@10 = 0,0657 (59% acima da popularidade), recall@10 = 0,0439 e cobertura de 17% do catálogo. Os exemplos variam mais que os do conteúdo: quem gostou de Orgulho e Preconceito, Jane Eyre e O Morro dos Ventos Uivantes recebe Razão e Sensibilidade, Mulherzinhas e E o Vento Levou.
- 2026-12-12 (etapa 7): análise em `notebooks/02_resultados.ipynb`, que treina os três modelos com a configuração final e avalia os 53.303 leitores. Intervalo de confiança de 95% por bootstrap (mil sorteios de leitores): SVD 0,0648 a 0,0666, conteúdo 0,0430 a 0,0445, popularidade 0,0403 a 0,0422; nenhum se encosta.
- 2026-12-12 (etapa 7): segmentos por número de notas no treino (até 60, 61 a 90, 91 a 120, mais de 120) e por quartil de "nicho" (mediana da popularidade dos livros lidos). O conteúdo acerta o dobro da popularidade entre leitores de nicho (0,056 contra 0,027) e com pouco histórico (0,046 contra 0,025); a popularidade ganha do conteúdo entre leitores de mais de 90 notas e de gosto popular.
- 2026-12-12 (etapa 7): com "só nota 5" como relevante, a ordem entre conteúdo (0,022) e popularidade (0,026) se inverte; o SVD continua na frente (0,037). A vantagem do conteúdo sobre a popularidade é frágil.
- 2026-12-12 (etapa 7): correção de uma impressão da etapa 5: na média dos leitores, é o SVD que mais recomenda autores já lidos (55%), não o conteúdo (39%); popularidade 23%. Os exemplos da etapa 5 eram casos extremos.
- 2026-12-12 (etapa 7): o segundo exemplo do notebook foi escolhido de propósito entre leitores em que o SVD acerta, e o notebook diz isso; o primeiro é um caso típico, sem acertos.
- 2026-12-12 (etapa 7): o notebook salva `resultados/comparacao_modelos.png` e `resultados/precisao_por_segmento.png`, usados no README.
- 2026-12-12 (etapa 8): a lógica da demo fica em `src/demo.py` (testável sem Streamlit) e a interface em `app/app.py`. Os três modelos ganharam o mesmo método `recomendar_para_livros`, então a app trata todos igual.
- 2026-12-12 (etapa 8): na demo os modelos são treinados com **todas** as notas (não há teste a proteger) e salvos enxutos, sem dados de leitores do treino (fatores, perfis, listas de lidos), porque a demo só atende leitores novos: 17 MB em `data/processed/demo/`, fora do git. A app carrega em cerca de 1 segundo.
- 2026-12-12 (etapa 8): casos estranhos tratados e testados: nenhum livro (a app pede um), um livro só (funciona, com aviso de que 3 ou mais é melhor), id fora do catálogo (ignorado), livro sem tag ou sem nota (o modelo mostra "sem informação suficiente" em vez de uma lista arbitrária). No dataset completo todo livro tem tags e notas, então o último caso não acontece na prática.
- 2026-12-12 (etapa 8): a busca usa os títulos originais em inglês, ordenados do mais avaliado para o menos. A escolha fica na URL (`?livros=...`).
- 2026-12-22 (etapa 9): LICENSE MIT em nome de "Ana Cunha", o nome usado em 4 dos 5 repositórios públicos dela com licença; o texto é idêntico ao do projeto-cinema-ead.
- 2026-12-22 (etapa 9): print da demo tirado pela Ana (`resultados/demo.png`, modo escuro do navegador) e incluído no README depois de Funcionalidades. Status do README: concluído.
- 2026-12-22 (etapa 9): conferência antes do primeiro commit: 45 arquivos para o git, o maior com 320 KB (notebook 01); `data/raw/`, `data/processed/` (artefatos da demo) e `.venv/` ignorados. As métricas que a Ana gerou no Windows são idênticas às da sessão.
- 2026-12-22 (etapa 9): publicado em https://github.com/analuisacunha/recomendador-livros (criado privado pela Ana, commit e push dela, depois aberto ao público). Conferido por um clone limpo: README, LICENSE e PLANO iguais aos da pasta, todas as imagens e links relativos do README existem, nenhum dado bruto no repositório.
- 2026-12-11 (etapa 0): teste de fumaça `tests/test_ambiente.py` confere a versão do Python e se cada biblioteca importa, para o `pytest` já ter algo a rodar.

## Pendências

_Coisas notadas durante uma etapa que pertencem a outra._

- v2: tirar tags de autor e de série do modelo de conteúdo (`harry-potter`, `jane-austen`, `brown` ganham peso alto no TF-IDF).
- v2: uma avaliação de "descoberta" que tire das recomendações os autores já lidos, já que 55% das sugestões do SVD são de autores conhecidos.
- v2: k = 100 foi o maior valor testado e ainda o melhor; vale testar 150 ou 200 fatores numa próxima versão.
- Etapa 7: séries (Harry Potter, Jogos Vorazes) devem gerar recomendações óbvias de "próximo volume"; vale comentar na análise.
- Etapa 5 ou v2: 2.200 pares do "quero ler" também têm nota (a pessoa marcou e depois leu). Se o `to_read.csv` for usado como sinal, tirar esses pares antes.

