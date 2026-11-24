# Guia do código

**Em resumo:** `python pipeline.py run` lê o export de sessões, corta cada viagem em janelas sobre segmentos de estrada
de 200 m, transforma cada janela em sequências (acelerómetro para o piso, velocidade/OBD para o tráfego), treina dois
encoders (TS2Vec e GRU autoencoder) só nas estradas com ≥ 3 sessões, agrupa os vetores com K-means, escolhe o melhor
modelo de cada alvo num benchmark em estradas que nenhum modelo viu, e escreve para a API a classe **de cada estrada**
(mediana de todas as sessões que a percorreram). Cada pasta é um passo; cada passo lê o que o anterior escreveu.

```text
pipeline.py ─▶ sessions ─▶ clean ─▶ train ─▶ cluster ─▶ evaluate ─▶ predict ─▶ explain
                  │           │        │         │           │           │
   raw/*.csv ─▶ ingestion     │   (2 modelos   (K-means   benchmark   road profile +
   OSM tiles ─▶ janelas,      │    × 2 alvos)   por        escolhe     padrão de tráfego
               pontos,        ▼                 modelo)    o modelo    ─▶ previsoes/*.csv
               segmentos   sequências                                     ─▶ API
                           + normalization.json
                  roads/ (cobertura, held-out, oversampling, profiles) é usado por train, cluster, evaluate, predict
```

## Raiz

| Ficheiro | O que faz |
|---|---|
| [`pipeline.py`](../pipeline.py) | A linha de comandos. [`main`](../pipeline.py#L63) lê o comando (`run`, um passo, `weather`), cria os `Paths` e chama [`run_step`](../pipeline.py#L34) para cada passo, por ordem ([L80-83](../pipeline.py#L80)). Os imports são feitos dentro de `run_step` para o passo `sessions` não precisar de carregar o torch. |
| [`config.py`](../config.py) | Todas as constantes, em `dataclass`es por passo ([`SessionConfig`](../config.py#L24), [`RoadDataRule`](../config.py#L143), [`TrainingConfig`](../config.py#L165), …), juntas em [`PipelineConfig`](../config.py#L229). [`input_shaping`](../config.py#L247) devolve as constantes que mudam o que o encoder vê: são guardadas com o modelo e a inferência recusa correr se mudarem. `MODELS` lista os dois modelos. |
| [`paths.py`](../paths.py) | Onde cada passo lê e escreve ([`Paths`](../paths.py#L25)). Duas raízes: `shared/datasets` (dados partilhados com a API) e esta pasta (artifacts, results); as variáveis `IAMGR_SHARED_DIR` / `IAMGR_WORK_DIR` mudam-nas, para testar numa cópia. |
| [`web_client.py`](../web_client.py) | Sessão HTTPS com o certificado do Windows ([`https_session`](../web_client.py#L23)), para o Overpass e o Open-Meteo (sem ela alguns PCs Windows falham com `CERTIFICATE_VERIFY_FAILED`). |

## 1. `ingestion/` — ler o export

| Ficheiro | O que faz |
|---|---|
| [`raw_telemetry.py`](../ingestion/raw_telemetry.py) | [`read_raw_file`](../ingestion/raw_telemetry.py#L31) confirma que o CSV é um export de sessões e lê **só** as colunas precisas (`usecols`): os nomes dos condutores nunca entram em memória. [`load_raw_telemetry`](../ingestion/raw_telemetry.py#L45) junta todos os exports da pasta, tira IMEIs inválidos ([`has_valid_imei`](../ingestion/raw_telemetry.py#L40)) e leituras repetidas. |

## 2. `sessions/` — viagens, estradas, janelas

O passo começa em [`build_sessions`](../sessions/build.py#L16):

1. [`trip_records`](../sessions/trips.py#L29): fica com as sessões `trip` do servidor e numera-as por hora de início.
2. [`moving_points`](../sessions/trips.py#L39): pontos com GPS e a andar; uma pausa > 300 s começa um troço novo (`new_stretch`).
3. [`match_points_to_roads`](../sessions/osm.py#L209) (em `osm.py`): descarrega/lê os tiles do OSM ([`OverpassTiles`](../sessions/osm.py#L32)), monta a rede de estradas em troços curtos ([`RoadNetwork`](../sessions/osm.py#L118)), dá a cada ponto a estrada mais próxima com penalização de rumo ([`match`](../sessions/osm.py#L163)) e o **segmento de 200 m** ([`segment_ids`](../sessions/osm.py#L191)).
4. [`cut_windows`](../sessions/windows.py#L48) (em `windows.py`): o regime pela velocidade suavizada e o corte em janelas de 100/300/850 m ([`window_numbers`](../sessions/windows.py#L24)).
5. [`rule_labels`](../sessions/rule_labels.py#L61) (em `rule_labels.py`): as labels antigas das regras que a API ainda mostra para comparar (`road_condition`, `traffic_flow`, `anomaly`) e as medições da janela (limite de velocidade, % acima do limite…). [`expand_io`](../sessions/rule_labels.py#L23) abre o `io_json` em colunas, aos bocados para não gastar GBs de memória.
6. [`update_vehicle_registry`](../sessions/vehicles.py#L13) (em `vehicles.py`): imei → `veh01`, `veh02`, …
7. `export.py`: escreve `janelas_dataset.csv` ([`windows_dataset`](../sessions/export.py#L35)), `trajetos.csv`, `sessoes_refs.csv` e `pontos.parquet` ([`points_table`](../sessions/export.py#L62): pontos em movimento **e parados**, com o segmento). [`write_csv_atomically`](../sessions/export.py#L85) escreve primeiro um `.part`, para a API nunca ler um CSV a meio.

## 3. `cleaning/` — as sequências que os modelos leem

Entrada: [`build_sequences`](../cleaning/build.py#L34), em modo `train` (faz o split e calcula as estatísticas) ou
`inference` (usa as do modelo e [`check_same_input_shaping`](../cleaning/normalization.py#L39) confirma que nada mudou).

| Ficheiro | O que faz |
|---|---|
| [`split.py`](../cleaning/split.py) | [`validation_sessions`](../cleaning/split.py#L13): 20 % das sessões de cada veículo para validação (por sessão, não por janela, para a validação não ver quase-cópias do treino). |
| [`accelerometer.py`](../cleaning/accelerometer.py) | O acelerómetro reduzido à vibração da estrada: derivadas ([`add_motion_signals`](../cleaning/accelerometer.py#L25)), sem gravidade nem manobras ([`remove_gravity_and_manoeuvres`](../cleaning/accelerometer.py#L64), uma regressão por sessão nas manobras do ponto e dos vizinhos, [`manoeuvres_with_neighbours`](../cleaning/accelerometer.py#L46)), escalado por veículo × banda de velocidade ([`fit_accelerometer_scales`](../cleaning/accelerometer.py#L104) / [`apply_accelerometer_scales`](../cleaning/accelerometer.py#L116)). |
| [`road_condition.py`](../cleaning/road_condition.py) | [`build_road_condition_sequences`](../cleaning/road_condition.py#L73): os 8 pontos centrais de cada janela, centrados, + módulo → `(n, 8, 4)`; metadados com o segmento, a velocidade, a viragem e o jerk (para verificar, não entram no modelo). Opcional: [`_without_sharp_turns`](../cleaning/road_condition.py#L54) deixa de fora as janelas que viram demasiado. |
| [`traffic.py`](../cleaning/traffic.py) | [`session_grid`](../cleaning/traffic.py#L23) põe cada viagem numa grelha de 1 s com as paragens; [`build_traffic_sequences`](../cleaning/traffic.py#L73) corta janelas de 60 s a cada 30 s → `(n, 60, 9)`, com um resumo legível ([`window_summary`](../cleaning/traffic.py#L50)), a hora e o tipo de dia ([`day_type`](../cleaning/traffic.py#L64)). |
| [`normalization.py`](../cleaning/normalization.py) | Guarda e lê o `normalization.json` (escalas, médias e desvios do treino). |
| [`sequence_set.py`](../cleaning/sequence_set.py) | [`SequenceSet`](../cleaning/sequence_set.py#L11): `values` + `mask` + `channels` + `meta` de um alvo, com `save`/`load` (`.npz` + `.parquet`). |

## 4. `roads/` — as regras da estrada (usadas por vários passos)

| Ficheiro | O que faz |
|---|---|
| [`coverage.py`](../roads/coverage.py) | Que segmentos têm ≥ 3 sessões ([`on_covered_road`](../roads/coverage.py#L30)) e o papel de cada sequência ([`row_roles`](../roads/coverage.py#L45)): coberta, held-out, treino, validação. Treino, cluster e benchmark usam sempre esta função, por isso dividem as linhas da mesma maneira. |
| [`holdout.py`](../roads/holdout.py) | [`is_held_out`](../roads/holdout.py#L21): 20 % dos segmentos, escolhidos por um hash do id (os mesmos quando entram dados). [`segment_folds`](../roads/holdout.py#L28): os folds das estradas de treino com que se escolhe o K, pelo mesmo tipo de hash. |
| [`oversampling.py`](../roads/oversampling.py) | [`oversampling_weights`](../roads/oversampling.py#L16): peso `n_janelas(segmento) ** -0.5`; [`draw_epoch`](../roads/oversampling.py#L23) sorteia uma epoch com esses pesos. |
| [`profile.py`](../roads/profile.py) | O **road profile**: [`profiles`](../roads/profile.py#L59) faz a média por (estrada, sessão) e depois a mediana entre sessões, para qualquer chave (segmento, ou segmento + intervalo de tempo); [`road_profiles`](../roads/profile.py#L85) é o caso do piso. Com recency weighting ligado usa [`weighted_median`](../roads/profile.py#L39). |
| [`traffic_pattern.py`](../roads/traffic_pattern.py) | O padrão de tráfego da estrada: [`pattern_tables`](../roads/traffic_pattern.py#L22) faz um profile por nível (segmento × tipo de dia × hora, segmento × hora, segmento) e [`window_patterns`](../roads/traffic_pattern.py#L34) dá a cada janela o nível mais fino com dados. |

## 5. `training/` — os dois modelos

O passo começa em [`train_encoders`](../training/train.py#L73): para cada alvo e cada modelo, [`train_one`](../training/train.py#L37)
escolhe as linhas (cobertas, não held-out), os pesos de oversampling, o ruído do tráfego e os road pairs do piso,
cria o modelo ([`build_model`](../training/models.py#L16)), treina-o, guarda-o e codifica todas as janelas.

```text
EncoderModel (encoder_model.py): batches + oversampling + early stopping + encode + save
   ├── TS2Vec (ts2vec.py)          batch_loss = contraste entre 2 recortes (+ road pairs no piso)
   │      └── TSEncoder (encoder.py): linear → blocos conv. dilatados → vetor por instante
   └── GRUAutoencoder (gru_autoencoder.py)   batch_loss = erro de reconstrução
          └── GRUNetwork: GRU bidirecional → vetor de 320 → GRU decoder → janela
```

| Ficheiro | O que faz |
|---|---|
| [`encoder_model.py`](../training/encoder_model.py) | [`EncoderModel`](../training/encoder_model.py#L19), a base comum: [`fit`](../training/encoder_model.py#L138) (epochs, validação, early stopping, cosine annealing), [`validation_loss`](../training/encoder_model.py#L112) (a mesma tarefa e o mesmo ruído do treino, com seed fixa), batches com oversampling, [`encode`](../training/encoder_model.py#L184), [`encode_perturbed`](../training/encoder_model.py#L195) (para calibrar a confiança), `save`. Cada modelo só define `build_network`, `batch_loss` e `embed`: é o que torna o benchmark justo. |
| [`ts2vec.py`](../training/ts2vec.py) / [`encoder.py`](../training/encoder.py) | O TS2Vec: [`batch_loss`](../training/ts2vec.py#L63) faz dois recortes sobrepostos ([`two_overlapping_crops`](../training/encoder.py#L113)) e a [`hierarchical_contrastive_loss`](../training/encoder.py#L90); no piso junta a perda dos road pairs. |
| [`road_pairs.py`](../training/road_pairs.py) | [`RoadPairs.partners`](../training/road_pairs.py#L27): para cada janela de treino, outra do mesmo segmento noutra sessão. |
| [`gru_autoencoder.py`](../training/gru_autoencoder.py) | O GRU autoencoder: [`GRUNetwork.encode`](../training/gru_autoencoder.py#L36) (com instantes escondidos no treino) e [`decode`](../training/gru_autoencoder.py#L43); [`batch_loss`](../training/gru_autoencoder.py#L62) compara a janela reconstruída com a janela limpa. |
| [`augmentation.py`](../training/augmentation.py) | [`GpsResampling`](../training/augmentation.py#L11): simula o GPS de 2-8 s do veh02 (tráfego). |
| [`models.py`](../training/models.py) | Os modelos por nome: [`build_model`](../training/models.py#L16) e [`load_encoder`](../training/models.py#L32) (o tipo fica gravado no ficheiro). |
| [`train.py`](../training/train.py) | O passo, descrito acima, mais as curvas de treino (`results/figures/training_curves.png`). |

## 6. `clustering/` — K-means, nomes e confiança

[`fit_clusters`](../clustering/fit.py#L236) chama [`fit_target`](../clustering/fit.py#L176) para cada alvo e modelo:

1. [`fitting_set`](../clustering/fit.py#L107): no piso, um vetor por segmento ([`segment_profile_vectors`](../clustering/fit.py#L62)); no tráfego, as janelas com oversampling.
2. A escolha do K, [`select_k`](../clustering/fit.py#L163): para cada candidato de `k_candidates`, [`score_k`](../clustering/fit.py#L127) treina o K-means num fold das estradas de treino ([`classes_with_k`](../clustering/fit.py#L116)) e mede o outro com a pontuação do benchmark; [`choose_k`](../clustering/fit.py#L152) fica com o maior ganho que não segue o veículo. [`search_k`](../clustering/fit.py#L69) só desenha a inércia e a silhouette. Depois, o K-means final com o K escolhido.
3. [`cluster_classes_for`](../clustering/fit.py#L89): o nome de cada cluster ([`naming.py`](../clustering/naming.py): piso pela vibração, tráfego pelas regras de velocidade e paragens).
4. Confiança: [`measured_agreement`](../clustering/fit.py#L96) mede quantas vezes cada janela de validação mantém a classe com ruído, e [`calibrate_temperature`](../clustering/confidence.py#L43) acerta `T` para que a confiança diga isso; [`predict_classes`](../clustering/confidence.py#L31) dá classe, confiança e probabilidades.
5. Guarda o K-means (com a impressão digital do encoder, para nunca se misturar com outro) e as atribuições de cada janela.

## 7. `evaluation/` — métricas e benchmark

| Ficheiro | O que faz |
|---|---|
| [`report.py`](../evaluation/report.py) | O passo ([`evaluate`](../evaluation/report.py#L170)): métricas e perfis de cada alvo e modelo ([`evaluate_road_condition`](../evaluation/report.py#L53), [`evaluate_traffic`](../evaluation/report.py#L94), [`road_profile_checks`](../evaluation/report.py#L30)), o benchmark com as linhas `rules` e as figuras. |
| [`metrics.py`](../evaluation/metrics.py) | As métricas sem labels: [`consistency`](../evaluation/metrics.py#L24) entre sessões, o acaso estratificado ([`chance_consistency`](../evaluation/metrics.py#L39), com velocidade, tipo de via e banda de viragem no piso: [`with_road_condition_strata`](../evaluation/metrics.py#L81)), [`gain`](../evaluation/metrics.py#L49), NMI, `vehicle_deviation`, [`stop_recall`](../evaluation/metrics.py#L91). |
| [`benchmark.py`](../evaluation/benchmark.py) | [`target_consistency`](../evaluation/benchmark.py#L55) é a pontuação de cada alvo (também a da escolha do K); [`score`](../evaluation/benchmark.py#L71) mede cada modelo nos segmentos held-out e [`rules_score`](../evaluation/benchmark.py#L76) a linha `rules`; [`select_models`](../evaluation/benchmark.py#L85) desqualifica quem segue o veículo, marca `beats_rules` e escolhe o vencedor de cada alvo; [`save_selection`](../evaluation/benchmark.py#L115) escreve `selected_models.json`. |
| [`explain.py`](../evaluation/explain.py) | O passo `explain` ([`explain`](../evaluation/explain.py#L252)): [`channel_ablation`](../evaluation/explain.py#L89) (que canais o encoder usa), [`surrogate`](../evaluation/explain.py#L156) e [`readable_tree`](../evaluation/explain.py#L184) (que features legíveis explicam os clusters, com os papéis de `FEATURE_ROLES`), [`turning_bands`](../evaluation/explain.py#L210) (o `poor` segue as curvas?). |
| [`weather.py`](../evaluation/weather.py) | O comando `weather`: chuva por sessão no Open-Meteo ([`session_rain`](../evaluation/weather.py#L67)) e se muda as classes ([`rain_effect`](../evaluation/weather.py#L79)). Fora do `run`. |

## 8. `inference/` — o ficheiro da API

[`predict`](../inference/predict.py#L153):

1. lê os vencedores ([`load_selection`](../evaluation/benchmark.py#L120)) e refaz as sequências em modo `inference`;
2. [`classify`](../inference/predict.py#L41): codifica com o modelo vencedor e atribui ao seu K-means;
3. [`add_road_condition`](../inference/predict.py#L96): cada janela da API recebe o road profile do seu segmento principal ([`main_segment_of_windows`](../inference/predict.py#L65));
4. [`add_traffic_flow`](../inference/predict.py#L116): o padrão de tráfego de cada janela de 60 s, e cada janela da API recebe o da janela de tráfego que mais se sobrepõe ([`overlapping_traffic_window`](../inference/predict.py#L77));
5. escreve `previsoes_nao_supervisionado.csv` (colunas da API) e `traffic_profile.csv`.

## `tests/`

Testes do que é fácil de partir sem dar erro: privacidade e repetidos na ingestion, viagens do servidor e pausas,
segmentos e map matching, cobertura e oversampling (nunca a mesma sequência duas vezes no batch), held-out estável,
road profile (uma sessão estranha não muda a estrada), padrão de tráfego (recua para níveis mais grosseiros), road
pairs, os dois modelos, confiança, nomes dos clusters e a escolha do vencedor; e, desde o 5.º treino
([`test_k_selection_and_explain.py`](../tests/test_k_selection_and_explain.py)): a escolha do K, os folds, o controlo
da viragem, a linha `rules`, a regressão com vizinhos, o filtro das curvas e as peças do explain.
`python -m pytest tests`.

## Conceitos usados

| Conceito | Numa frase | Documentação |
|---|---|---|
| `dataclass` | Uma classe só de campos com valores por omissão; aqui, cada grupo do config (`frozen=True`: não se muda por engano). | [docs.python.org](https://docs.python.org/3/library/dataclasses.html) |
| `groupby` (pandas) | Agrupa linhas por uma chave e calcula por grupo; é o motor do road profile (média por sessão, mediana por estrada). | [pandas groupby](https://pandas.pydata.org/docs/user_guide/groupby.html) |
| Parquet / `.npz` | Ficheiros binários com tipos (parquet para tabelas, npz para arrays do numpy), mais rápidos e fiéis que CSV. | [Parquet](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_parquet.html) · [npz](https://numpy.org/doc/stable/reference/generated/numpy.savez_compressed.html) |
| KD-tree | Estrutura que encontra os vizinhos mais próximos sem comparar com todos; aqui, os troços de estrada mais perto de cada ponto. | [scipy cKDTree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html) |
| Contrastive learning (TS2Vec) | Aprender vetores pedindo que duas versões do mesmo exemplo fiquem perto e exemplos diferentes longe, sem labels. | [artigo TS2Vec](https://arxiv.org/abs/2106.10466) |
| InfoNCE | A perda do contraste: uma cross entropy em que a "classe certa" de cada exemplo é o seu par. | [torch cross_entropy](https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) |
| GRU / autoencoder | Uma rede recorrente que lê uma sequência passo a passo; um autoencoder comprime e reconstrói, e o vetor do meio é a representação. | [torch.nn.GRU](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html) |
| Early stopping, cosine annealing | Parar quando a validação deixa de melhorar; baixar o learning rate em forma de cosseno ao longo das epochs. | [CosineAnnealingLR](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html) |
| K-means com `sample_weight` | Agrupa vetores em K grupos à volta de centróides; os pesos fazem algumas linhas contar mais (o oversampling). | [sklearn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) |
| NMI, ARI, silhouette | Quanto duas divisões partilham informação (NMI), concordam (ARI), e quão separados estão os grupos (silhouette). | [sklearn clustering metrics](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation) |
| Held-out por hash | Um conjunto de teste escolhido por uma função fixa do id, por isso não muda quando entram dados. | [hashlib](https://docs.python.org/3/library/hashlib.html) |
| Validação cruzada (folds) | Treinar numa parte dos dados e medir na outra, e trocar; aqui escolhe o K sem tocar nas estradas do benchmark. | [sklearn cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) |
| Gradient boosting | Muitas árvores pequenas, cada uma a corrigir os erros das anteriores; aqui é o modelo substituto que aprende os clusters. | [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) |
| Permutation importance | Baralhar uma feature e ver quanto a accuracy cai: o quanto o modelo precisava dela. | [sklearn permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) |
| Árvore de decisão | Perguntas sim/não sobre as features até chegar a uma classe; com profundidade 3 lê-se como regras. | [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/tree.html) |
| pytest | Corre as funções `test_*` e mostra as que falham. | [docs.pytest.org](https://docs.pytest.org/) |

## Como ver a correr

- `python -m pytest tests -q`: 45 testes em ~35 s, sem dados.
- `python pipeline.py sessions` e depois abrir `../shared/datasets/janelas/pontos.parquet` com pandas: cada ponto
  tem `segment_id`; `pd.read_parquet(...).groupby("segment_id").session_id.nunique().describe()` mostra quantas
  sessões tem cada segmento.
- `python pipeline.py run --epochs 1` (CPU, para ver todos os passos; os modelos não prestam) e depois
  `results/benchmark.csv` (quem ganhou e porquê) e as colunas `road_condition_window_pred` vs `road_condition_pred` do
  ficheiro de previsões: onde diferem, o road profile corrigiu uma viagem.
