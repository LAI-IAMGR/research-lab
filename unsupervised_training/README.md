# Treino não supervisionado

Estado do piso (`good` / `poor`) e do tráfego (`stopped` … `highway_flow`) de cada janela que os veículos
percorreram, aprendidos sem labels. Dois modelos por alvo, **TS2Vec** (contrastive learning) e **GRU autoencoder**
(reconstrução), K-means sobre os seus vetores, e um benchmark que escolhe o modelo que a API usa. As classes são
decididas **por estrada**, com todas as sessões que a percorreram, e não por viagem. As previsões são a fonte da API.

- Como funciona, com o diagrama: [docs/pipeline.md](docs/pipeline.md)
- O que faz cada pasta e cada ficheiro: [docs/code_guide.md](docs/code_guide.md)
- Todas as decisões e porquê: [docs/decisoes.md](docs/decisoes.md)
- O que foi tentado antes (versão em notebooks): [docs/research_log.md](docs/research_log.md)

## Depois de juntar dados novos

1. Pôr o export de sessões do servidor (`all_sessions_<n>sess_<n>pts_<data>.csv`) em `../shared/datasets/raw/`.
   Os exports são cumulativos: podem ficar vários na pasta (os registos repetidos são removidos) ou só o mais recente.
   A pasta está fora do git (o ficheiro tem centenas de MB).
2. No servidor com GPU, dentro desta pasta, no environment `iamgr`:

   ```bash
   python pipeline.py run
   # ou, para continuar depois de fechar o terminal:
   nohup python pipeline.py run > pipeline.log 2>&1 &
   ```

3. Na API: `uv run python -m scripts.load_janelas --replace`.

O `run` refaz tudo a partir do export: sessões, sequências, os dois modelos, clusters (com a escolha do K),
avaliação, benchmark, previsões e o explain. Da primeira vez que aparecem zonas novas descarrega os seus tiles do OSM (é lento quando os servidores
públicos do Overpass estão ocupados; se falhar, correr outra vez continua a partir dos tiles em cache).

## Comandos

| Comando | O que faz |
|---|---|
| `python pipeline.py run` | todos os passos, do export ao ficheiro da API |
| `python pipeline.py run --from train` | recomeça num passo: `sessions`, `clean`, `train`, `cluster`, `evaluate`, `predict`, `explain` |
| `python pipeline.py <passo>` | só um passo |
| `python pipeline.py predict` | previsões novas com os modelos já treinados (sem treino) |
| `python pipeline.py explain` | o que os clusters seguem: canais, features legíveis, curvas (`results/explain_*`) |
| `python pipeline.py run --epochs 1` | smoke test em CPU (os modelos não prestam, mas todos os passos correm) |
| `python pipeline.py weather` | a chuva muda as classes? (`results/weather_check.csv`, precisa de internet) |
| `python -m pytest tests` | testes unitários |

O treino usa `cuda` e passa para CPU sozinho, onde uma epoch demora minutos: treinar no servidor.

## Estrutura

```text
unsupervised_training/
├── pipeline.py        linha de comandos: corre os passos por ordem
├── config.py          todas as constantes ajustáveis, agrupadas por passo
├── paths.py           onde cada passo lê e escreve
├── web_client.py      sessão HTTPS para o Overpass e o Open-Meteo
├── ingestion/         ler o export, tirar nomes de condutores, IMEIs inválidos e repetidos
├── sessions/          viagens do servidor, map matching OSM, segmentos de 200 m, janelas, labels das regras
├── cleaning/          sequências do piso e do tráfego, normalização guardada para a inferência
├── roads/             segmentos com dados suficientes, held-out, oversampling, road profile, padrão de tráfego
├── training/          TS2Vec, GRU autoencoder, road pairs, passo de treino
├── clustering/        K-means, nomes das classes, confiança calibrada
├── evaluation/        métricas sem labels, benchmark, perfis, figuras, verificação da meteorologia
├── inference/         ficheiro de previsões para a API e tabela do tráfego típico
├── tests/             testes unitários
├── docs/              diagrama, explicação, guia do código, decisões, research log
├── results/           tabelas e figuras da avaliação (no git)
└── artifacts/         sequências, embeddings, modelos, atribuições (regenerados, fora do git)
```

## Saídas

| Ficheiro | Passo | Conteúdo |
|---|---|---|
| `../shared/datasets/janelas/janelas_dataset.csv`, `trajetos.csv`, `sessoes_refs.csv`, `veiculos.csv` | sessions | janelas (partilhadas com a API) |
| `../shared/datasets/janelas/pontos.parquet` | sessions | todos os registos das viagens, em movimento e parados, com o segmento de estrada |
| `artifacts/sequences/train/` | clean | `<alvo>.npz` (values, mask, channels) + `<alvo>_meta.parquet` + `normalization.json` |
| `artifacts/models/encoder_<alvo>_<modelo>.pt`, `normalization.json` | train | encoders (TS2Vec e GRU) e as estatísticas com que foram treinados |
| `artifacts/models/clusters_<alvo>_<modelo>.joblib` | cluster | K-means, classe de cada cluster, temperatura da confiança, impressão digital do encoder |
| `artifacts/models/selected_models.json` | evaluate | o modelo vencedor de cada alvo (o que a inferência usa) |
| `results/` | cluster, evaluate | `benchmark.csv` (com a linha `rules` de cada alvo), `evaluation_*.csv`, `profile_*_<modelo>.csv`, `k_selection.csv` (o ganho de cada K e o escolhido), `confidence_reliability.csv`, `figures/` |
| `results/explain_*` | explain | `explain_channel_ablation.csv`, `explain_surrogate.csv`, `explain_importance.csv`, `explain_turning_bands.csv`, `explain_tree_<alvo>_<modelo>.txt` |
| `../shared/datasets/previsoes/previsoes_nao_supervisionado.csv` | predict | uma linha por janela, para a API |
| `../shared/datasets/previsoes/traffic_profile.csv` | predict | tráfego típico de cada segmento e intervalo de tempo (a API ainda não o lê) |

As previsões mantêm as colunas da API: `<alvo>_pred`, `_conf`, `_modelo`, `_cluster` para `road_condition` e
`traffic_flow`, as labels antigas das regras como `<alvo>_label`, `model_version`, `processed_utc`, `trajeto`.
`unknown` (conf 0) quer dizer que o segmento da janela foi percorrido em menos de 3 sessões. A API mostra como
`unknown` as previsões abaixo de `CONF_MIN` (0.5). A API aceita qualquer nome de classe, por isso uma classe nova
chega ao front end sem mudar a API (só a descrição das classes em `api/app/schemas/road.py`).

## Ficheiros da versão antiga

As pastas `datasets/` e `models/` e os ficheiros `*.log` aqui são saídas locais da versão em notebooks (fora do git).
O pipeline novo não as lê: apagar depois do primeiro `python pipeline.py run` no servidor.
