# IAMGR

Inteligência Artificial aplicada à Mobilidade Rodoviária

### Como começar

Não têm environment:

- conda env create --file environment.yaml
- conda activate iamgr

Têm environment:

- conda activate iamgr
- conda env update --file environment.yaml --prune

Exportar env:

- conda env export > environment.yaml

### Correr o pipeline

Fetch dos dados, sessões e limpeza de uma vez (no environment `iamgr`, na raiz do repositório):

- python run_pipeline.py
- python run_pipeline.py --treino (corre também o 04_treino.ipynb no fim)
- python run_pipeline.py --desde limpeza (começa num passo: fetch, sessoes, limpeza ou treino)
- python run_pipeline.py --sem-outputs (não guarda os outputs nos notebooks)

O pipeline para no primeiro notebook que falhar.

### Dar targets aos dados novos

Depois de o pipeline correr (no servidor, por cron, uma vez por dia):

- python run_pipeline.py && python prever.py && (cd ../api && uv run python -m scripts.load_janelas --replace)

O `prever.py` aplica os modelos escolhidos (`MODELOS`, no topo do ficheiro) a todas as janelas e escreve `datasets/previsoes/previsoes.csv`: os dados da janela, a label das regras/OSM, a previsão e a confiança de cada alvo, e o trajeto GPS da janela (para o mapa). O `load_janelas` da API substitui a tabela `janelas` da base de dados por este ficheiro. Tem sempre todas as janelas, para substituir a tabela inteira na base de dados. Não treina nada: usa os modelos e o pré-processamento que o treino deixou em `models/` (`python run_pipeline.py --desde limpeza --treino` para treinar outra vez).
