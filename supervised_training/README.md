# Treino supervisionado

Primeira investigação: classificar cada janela (`road_group`, `surface_type`, `road_condition`,
`speed_compliance`, `traffic_flow`) com labels geradas por regras e pelo OpenStreetMap.

Conclusão: as labels eram inconsistentes (o `road_condition` da mesma estrada mudava de sessão
para sessão), a classificação foi fraca e a limpeza pode não ter sido a melhor. Por isso o trabalho
continua em [`../unsupervised_training`](../unsupervised_training). Esta pasta fica como referência.

Todos os comandos correm dentro desta pasta (`cd supervised_training`), no environment `iamgr`.
Os dados comuns (brutos, cache OSM, janelas, previsões) estão em `../shared/datasets/`.

### Correr o pipeline

Fetch dos dados, sessões e limpeza de uma vez:

- python run_pipeline.py
- python run_pipeline.py --treino (corre também o 04_treino.ipynb no fim)
- python run_pipeline.py --desde limpeza (começa num passo: fetch, sessoes, limpeza ou treino)
- python run_pipeline.py --sem-outputs (não guarda os outputs nos notebooks)

O pipeline para no primeiro notebook que falhar.

### Dar targets aos dados novos

Depois de o pipeline correr (no servidor, por cron, uma vez por dia):

- python run_pipeline.py && python procurar_hiperparametros.py --retreinar && python prever.py --modelos models_producao && (cd ../../api && uv run python -m scripts.load_janelas --replace)

Nota: o `load_janelas` da API ainda lê `research-lab/datasets/previsoes/previsoes.csv`; o ficheiro passou para `research-lab/shared/datasets/previsoes/previsoes.csv` e a API tem de ser ajustada.

O `--retreinar` treina os modelos de `MODELOS` (no `prever.py`) nos dados novos, com os hiperparâmetros guardados em `resultados_otimizados/hiperparametros/estudos/`, e guarda-os em `models_producao/`. Não faz procura; se falhar, os modelos anteriores ficam como estavam.

O `prever.py` aplica os modelos escolhidos (`MODELOS`, no topo do ficheiro) a todas as janelas e escreve `../shared/datasets/previsoes/previsoes.csv`: os dados da janela, a label das regras/OSM, a previsão e a confiança de cada alvo, e o trajeto GPS da janela (para o mapa). Tem sempre todas as janelas, para substituir a tabela inteira na base de dados. Não treina nada: usa os modelos e o pré-processamento que o treino deixou em `models/` (`python run_pipeline.py --desde limpeza --treino` para treinar outra vez).

### Procura de hiperparâmetros

Procura os melhores hiperparâmetros (e o otimizador: Adam, AdamW ou SGD em mini-batches) de todos os modelos, treina-os e avalia-os. `models/` e `resultados/` (o treino sem otimização) nunca são alterados; os modelos novos vão para `models_otimizados/` e os resultados para `resultados_otimizados/`, reescritos em cada execução, com a comparação em `resultados_otimizados/hiperparametros/antes_vs_depois.*`.

- python procurar_hiperparametros.py --rapido (teste de fumo, ~15 min, em `procura_hp/rapido/`)
- nohup python procurar_hiperparametros.py --workers 8 > procura.log 2>&1 & (no servidor; se parar, o mesmo comando continua onde estava)
- python prever.py --modelos models_otimizados (previsões com os modelos otimizados)
