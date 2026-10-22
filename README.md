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
- python run_pipeline.py --treino (corre também o training.ipynb no fim)
- python run_pipeline.py --desde limpeza (começa num passo: fetch, sessoes, limpeza ou treino)
- python run_pipeline.py --sem-outputs (não guarda os outputs nos notebooks)

O pipeline para no primeiro notebook que falhar.
