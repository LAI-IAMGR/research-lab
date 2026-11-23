# Research log (versão em notebooks, até 2026-11-17)

> Este é o README da versão em notebooks desta pasta, guardado como registo do que foi tentado e porquê. Os dados
> eram os CSVs diários (`brutos/`, 3 veículos, 26/06 a 16/10) e as viagens eram cortadas por pausas > 300 s.
> Os nomes referem-se aos notebooks antigos: `02_sessoes` → `sessions/`, `03_limpeza` → `cleaning/`,
> `04_representacao` → `training/`, `05_clusters` → `clustering/` + `evaluation/`, `prever.py` → `inference/`,
> `confianca.py` → `clustering/confidence.py`, `ts2vec.py` → `training/`. Classes: `bom`/`mau` → `good`/`poor`,
> `parado` → `stopped`, `pára-arranca` → `stop_and_go`, `lento` → `slow`, `urbano fluido` → `urban_flow`,
> `estrada fluida` → `road_flow`, `via rápida livre` → `highway_flow`. A consistência abaixo foi medida por OSM way;
> o pipeline novo mede-a por segmento de 200 m e em segmentos held-out, por isso os números não são comparáveis.


Objetivo: os modelos aprendem sozinhos a estrutura dos dados e as classes saem daí, só para dois alvos:

- **road_condition**: estado do piso (bom / mau; com K = 3 também razoável)
- **traffic_flow**: estado do tráfego (ex.: pára-arranca / lento / urbano fluido / via rápida livre)

Só modelos de deep learning. Os outros alvos da abordagem supervisionada (`road_group`, `surface_type`,
`speed_compliance`) ficam de fora.

> Estado: **pipeline completo: dados → sequências → TS2Vec → K-means.** O treino completo corre no servidor com GPU.
> Depois do 2.º treino completo (2026-11-17, ver "Segundo treino completo") mudaram o piso (amostragem regular, sem
> manobras, centrado por janela, K = 2), os nomes e o K do tráfego (K = 10) e a confiança (calibrada; `CONF_MIN`
> 0.5). O 3.º treino completo (ver "Terceiro treino completo") confirmou as correções; depois dele mudaram só a
> referência do piso, a classe `parado` do tráfego e a estabilidade (`05_clusters`, sem treinar outra vez). Falta: o
> pára-arranca parcial não tem classe própria. O `prever.py` dá cluster às janelas novas e é a fonte da API (só estes
> dois alvos; ver "Previsões"). Opcional: procura de hiperparâmetros (ver abaixo).

## Como correr

Dentro desta pasta, no environment `iamgr` (precisa do `pyarrow`, já no `environment.yaml`):

- python run_pipeline.py --desde sessoes --treino (tudo menos o fetch: sessões, pontos, sequências, TS2Vec, clusters)
- python run_pipeline.py --desde limpeza --treino (refaz as sequências, treina o TS2Vec e refaz os clusters; é o
  que é preciso depois de mudar o `03_limpeza`, sem voltar a ler os dados brutos)
- python run_pipeline.py --desde representacao (só treina o TS2Vec e refaz os clusters)
- python run_pipeline.py --desde clusters (só refaz o K-means, ex.: depois de mudar `K_FINAL`)
- nohup python run_pipeline.py --desde sessoes --treino > pipeline.log 2>&1 & (no servidor)

O `04_representacao` usa `DEVICE = "cuda"` e passa para CPU sozinho se não houver GPU. A configuração é para
**treino intensivo na GPU** (até 300 épocas); em CPU usar só `EPOCAS=2 python run_pipeline.py --desde representacao`
para testar.

| Ficheiro | Escrito por | Conteúdo |
|---|---|---|
| `../shared/datasets/janelas/pontos.parquet` | `02_sessoes` | um registo por linha, movimento **e paragens**, com GPS, acelerómetro, OBD, janela e estrada OSM |
| `datasets/processados/piso.npz` + `piso_meta.parquet` | `03_limpeza` | sequências do piso, uma por janela do `02_sessoes` |
| `datasets/processados/trafego.npz` + `trafego_meta.parquet` | `03_limpeza` | sequências do tráfego, janelas de tempo |
| `datasets/processados/normalizacao.json` | `03_limpeza` | split, canais e estatísticas de normalização |
| `models/ts2vec_<alvo>.pt` | `04_representacao` | encoder TS2Vec treinado |
| `datasets/processados/<alvo>_embeddings.npy` | `04_representacao` | um vetor de 320 por janela |
| `resultados/clusters_<alvo>.parquet`, `perfil_<alvo>.csv`, `avaliacao.csv`, `escolha_k.csv`, `graficos/` | `05_clusters` | cluster, classe e confiança de cada janela, perfil e avaliação |
| `models/kmeans_<alvo>.joblib`, `models/normalizacao.json` | `05_clusters` | K-means, nome de cada cluster, temperatura da confiança e as estatísticas do `03_limpeza` com que o encoder foi treinado (para o `prever.py`) |
| `datasets/prever/` | `03_limpeza` em modo prever | sequências dos dados novos, com a normalização do treino |
| `../shared/datasets/previsoes/previsoes_nao_supervisionado.csv` | `prever.py` | todas as janelas, com o piso e o tráfego por clusters (a fonte da API) |

### Previsões (para a API)

As previsões desta abordagem são a verdade da API: a API só tem estes dois alvos e não depende do
`supervised_training`. Depois do treino (o `05_clusters` guarda o K-means e a normalização em `models/`; com um
encoder já treinado basta `python run_pipeline.py --desde clusters`):

- python run_pipeline.py --prever (dados novos: fetch, sessões e sequências com a normalização **do treino**, em `datasets/prever/`)
- python prever.py (escreve `../shared/datasets/previsoes/previsoes_nao_supervisionado.csv`)
- na API: uv run python -m scripts.load_janelas --replace (lê esse ficheiro por omissão)

O `prever.py` lê as janelas dos ficheiros partilhados do `02_sessoes` (`janelas_dataset.csv`, `trajetos.csv` e a
tabela `veiculos.csv`, a mesma do supervisionado) e escreve uma linha por janela: os dados da janela sem o IMEI, as
labels das regras só de `road_condition`, `traffic_flow` e `anomaly` (para comparar), e as previsões:

| Colunas | Classes |
|---|---|
| `road_condition_pred`, `_conf`, `_modelo`, `_cluster` | `good` / `poor` (`fair` com K = 3), pelo `PISO_API`; `unknown` com conf 0 nas janelas sem sequência de piso (quase todas as do veh02) |
| `traffic_flow_pred`, `_conf`, `_modelo`, `_cluster` | `stopped`, `stop_and_go`, `slow`, `urban_flow`, `road_flow`, `highway_flow`, pelo `TRAFEGO_API` (`parado`, `pára-arranca`, `lento / congestionado`, ...): a classe da janela de tráfego de 60 s da mesma sessão que mais se sobrepõe no tempo; `unknown` com conf 0 quando nenhuma se sobrepõe |

Os clusters com o mesmo nome (`urbano fluido` e `urbano fluido 2`) são uma só classe; o `_cluster` guarda o número
do K-means. Um nome de cluster que não está no `PISO_API` / `TRAFEGO_API` para o `prever.py`: tem de ser
acrescentado aí e nos tipos da API (`RoadCondition` / `TrafficFlow` em `api/app/schemas/janela.py`).

O `_conf` é a pertença calibrada do `confianca.py`: `exp(-d² / T)` aos centróides, com a temperatura `T` calibrada no
`05_clusters` para que conf = 0.7 queira dizer "em ~70 % das perturbações a que o encoder é indiferente, a janela fica
na mesma classe". A API mostra `unknown` abaixo de `CONF_MIN = 0.5` (`api/app/core/config.py`; pode ser mudado pela
variável de ambiente `CONF_MIN`).

O `03_limpeza` em modo prever nunca recalcula o split nem as estatísticas: os dados novos chegam ao encoder na escala
com que ele foi treinado. As sequências e o `normalizacao.json` do treino (`datasets/processados/`) não são tocados.

Cada `.npz` tem `X` (n, comprimento, canais), `mask` (n, comprimento; 1 = dado real) e `canais`. Os metadados têm
o split (`treino` / `val`), o veículo, a estrada e as labels antigas das regras (`regra_*`, só para comparar).
Os dados, os embeddings e os modelos são regenerados e não vão para o git.

**O que foi removido desta pasta** (era do supervisionado; continua em `../supervised_training/`):
`04_treino.ipynb`, `exploracao.ipynb`, `avaliar_modelos.py`, `procurar_hiperparametros.py` e `prever.py`.
O `02_sessoes` mantém as regras e as labels manuais porque escreve os ficheiros partilhados (`janelas_dataset.csv`,
usado pelo supervisionado e pela API) e calcula o limite de velocidade; o não supervisionado só usa as janelas, a
estrada OSM e o limite.

## Porque é que o supervisionado falhou (o que o plano tem de evitar)

1. Os targets eram **regras do `02_sessoes`**, não verdade de terreno (não há labels manuais).
   O `road_condition` era **relativo por construção**: o desvio-padrão do |acc| (acima de 20 km/h) passa a
   percentil dentro de cada grupo (veículo, banda de velocidade de 20 km/h, tipo de piso), e esse percentil
   é cortado em 60 % good, 30 % fair, 10 % poor. Cada grupo tem sempre ~10 % de `poor`, mesmo que só tenha
   estradas boas, e a mesma estrada percorrida a outra velocidade cai noutra banda e muda de classe. Esta
   é a causa principal da variação de sessão para sessão.
2. O `traffic_flow` era `velocidade / limite OSM` (≥ 0.7 free, ≥ 0.4 slow, senão congested): depende
   do limite do OSM estar certo e não vê paragens nem pára-arranca dentro da janela.
3. O sinal de vibração vem do acelerómetro a ~1 Hz e depende da **velocidade, do veículo e da montagem
   da caixa**, não só da estrada. Há 3 veículos e veh01 tem 66 % das janelas.
4. As janelas guardam só **medianas** dos sinais: perde-se a variação dentro da janela, que é exatamente
   o que mede a vibração e o pára-arranca.

## Regras do pipeline antigo: o que foi ignorado ou ajustado

Regra: se uma regra do pipeline supervisionado piora esta abordagem, é ignorada ou ajustada, e fica anotada aqui.
O `janelas_dataset.csv` e as regras do `02_sessoes` continuam iguais, para o `supervised_training` não mudar;
os ajustes estão só na exportação dos pontos e no `03_limpeza` desta pasta.

| Regra antiga | Problema | O que se fez |
|---|---|---|
| `KM_CAR_HAS_STOP = 3`: o `02_sessoes` deita fora os pontos a ≤ 3 km/h | as paragens desaparecem, e são o que define o pára-arranca e o congestionamento | **ajustada**: o `pontos.parquet` inclui os pontos parados entre o início e o fim de cada sessão (`parado = True`). A box regista a ~1 Hz parada com a ignição ligada e o RPM ao ralenti (~1000) aparece |
| Labels por regras (`road_condition` por percentis, `traffic_flow` por rácio, `roughness_index`) | relativas e inconsistentes entre sessões (ver acima) | **ignoradas como alvo e como entrada**; ficam nos metadados como `regra_*`, só para comparar |
| Janelas pelo regime de velocidade (100 / 300 / 850 m) para tudo | uma janela urbana tem ~9 pontos (~10 s): pouco para ver pára-arranca, e o corte depende da própria velocidade | **tráfego: ignorada**, janelas de tempo de 60 s com passo de 30 s (o professor sugere 30 s a 2 min). **Piso: mantida** por agora (cada janela está numa só estrada, o que permite comparar a mesma estrada entre sessões) |
| Medianas por janela como features | perdem a variação dentro da janela | **ignoradas**: sequências ponto a ponto |
| Gravidade e orientação da caixa no acelerómetro (as regras usavam o módulo bruto) | o módulo bruto mistura gravidade, montagem, manobras e vibração | **ajustada**: tira-se a mediana de cada eixo por sessão, a parte explicada pelas manobras (regressão de cada eixo na aceleração longitudinal e lateral, por sessão), escala-se pelo IQR de cada veículo **e banda de velocidade de 20 km/h** (só sessões de treino) e centra-se cada eixo em cada janela (inclinação, curvas longas) |
| Derivadas do acelerómetro com passos até 5 s (`DT_MAX_S`) | o veh02 regista a cada 2-8 s: no 2.º treino completo todas as janelas dele eram `mau` | **ajustada**: o piso só usa pontos a ≤ 2 s do anterior (`PISO_DT_MAX_S`); quase todas as janelas do veh02 ficam sem piso (`unknown`) |
| Velocidade como canal do piso (primeira versão deste plano) | no primeiro teste o modelo agrupou por velocidade (`bom` a 84 km/h, `mau` a 38 km/h) | **ignorada**: a velocidade saiu dos canais do piso; a escala por banda de velocidade (linha acima) tira-lhe o efeito na vibração. É a mesma ideia das bandas das regras antigas, mas sem percentis |
| `ROUGH_MIN_KMH = 20` (vibração só acima de 20 km/h) | continua a fazer sentido: devagar a vibração quase não depende do piso | **mantida**: pontos do piso abaixo de 20 km/h não entram |
| Limite de velocidade só nos pontos em movimento com estrada OSM | os pontos parados não têm estrada | **ajustada**: quando parado fica o limite da última estrada da sessão; sem limite, `lim_ok = 0` |

## Sinais disponíveis (verificado nos dados brutos)

| Sinal | IO | veh01 | veh02 | veh03 |
|---|---|---|---|---|
| Acelerómetro X/Y/Z | 17-19 | sim | sim | sim |
| Velocidade GPS | — | sim | sim | sim |
| RPM, carga do motor, velocidade OBD | 36, 31, 37 | **não** | ~81 % | ~90 % |
| Posição do acelerador | 41 | não | não | não |
| Consumo OBD | 60 | não | não | não |

O veh01 (66 % dos dados) não tem OBD. Os canais OBD vão a 0 com um canal `obd_ok`; o modelo tem de funcionar com e
sem OBD (ver riscos). O consumo GPS (IO 13) não entra: é calculado a partir da velocidade, não acrescenta nada.

## Plano

### 1. Dados (partilhados): feito

- Os modelos usam os **dados ponto a ponto** (~1 registo por segundo), não as medianas.
- O `02_sessoes` desta pasta exporta `../shared/datasets/janelas/pontos.parquet` (ver tabela acima). O resto do
  notebook é igual ao do supervisionado, por isso os ficheiros partilhados que já existiam saem iguais.
- Proposta (por fazer): passar `01_fetch` e `02_sessoes` para `shared/`, para haver só uma cópia a escrever os dados
  comuns.

### 2. Limpeza e sequências (`03_limpeza`): feito

Cada alvo usa **sinais diferentes** (indicação do professor: o tráfego não pode usar os dados do piso).

**Piso (`road_condition`)**: uma sequência por janela do `02_sessoes`, com **exatamente `PISO_N_PONTOS` = 8 pontos**
em movimento acima de 20 km/h (os do centro da janela; as janelas com menos ficam de fora: ~14 700 sequências em
vez de 18 380). O comprimento
é fixo porque, com 5 a 32 pontos, o primeiro treino completo agrupou pelo comprimento (ver "Primeiro treino completo").
Só pontos com **amostragem regular** (≤ `PISO_DT_MAX_S` = 2 s do anterior). Canais: aceleração dinâmica X/Y/Z e
módulo. O acelerómetro vem sem gravidade, **sem a parte das manobras** (por sessão, cada eixo menos a sua regressão
na aceleração longitudinal e lateral; as manobras explicam 14-26 % da variância do eixo Y), escalado por veículo e
banda de velocidade e **centrado em cada janela**. A aceleração longitudinal, a taxa de viragem, o jerk e a
velocidade **não** entram (ficam nos metadados para verificar: `viragem_std_dps`, `acc_lat_std_ms2`,
`acc_long_std_ms2`, `jerk_medio`, `speed_median_kmh`). Até ao 2.º treino completo a aceleração e a viragem entravam
como "contexto" e o jerk como canal, mas o encoder usava-os para agrupar pelas curvas: o jerk tem correlação ~0.5
com a viragem, antes e depois de tirar as manobras (o módulo ~0.08), e a ~1 Hz a variação entre duas amostras
seguidas não diz mais da vibração do que o módulo (ver "Segundo treino completo").

**Tráfego (`traffic_flow`)**: cada sessão numa grelha de 1 s com as paragens; buracos até 10 s interpolados, maiores
com máscara 0; janelas de 60 s a cada 30 s com pelo menos 70 % de dados. Canais (cruzamento sugerido pelo professor):

| Canal | Para quê |
|---|---|
| `speed_kmh` (GPS) | velocidade média e oscilações |
| `racio_limite` = velocidade / limite OSM (cortado a 2) + `lim_ok` | 40 km/h na cidade é normal, na autoestrada é congestionamento: o modelo não tem de adivinhar o tipo de via |
| `accel_long_ms2` (derivada da velocidade) | frequência de arranques e travagens |
| `parado` | % de tempo parado, paragens curtas |
| `rpm`, `engine_load_pct`, `speed_obd_kmh` + `obd_ok` | ralenti num semáforo vs. esforço a baixa velocidade (subida) |

O acelerómetro **não** entra no tráfego. Para cada janela guarda-se também um **resumo interpretável** (velocidade
média e desvio, % parado, nº de paragens, arranques e travagens, rácio médio, RPM médio, % ao ralenti, carga
média, hora, dia da semana, classe OSM) para dar nome aos clusters, não como entrada.

Split por **sessão**: 20 % das sessões de cada veículo para validação, o mesmo nos dois alvos. A normalização vem só
das sessões de treino. Outliers: a aceleração longitudinal é cortada a ±8 m/s² (acima disso são saltos do GPS) e
todos os canais contínuos normalizados a ±10.

**Resultado (dados até 2026-10-16)**: 346 696 pontos (5.7 % parados) de 610 sessões.

| Conjunto | Forma | Notas |
|---|---|---|
| Piso | 18 380 × 32 × 7 (com 5 a 32 pontos; com 8 pontos fixos: 14 739 × 8 × 7) | veh01 14 731, veh02 2 015, veh03 1 634; 3 824 janelas ficaram de fora por terem poucos pontos acima de 20 km/h. 1 384 estradas OSM foram percorridas em ≥ 2 sessões (16 053 janelas): é aqui que se mede a consistência |
| Tráfego | 15 187 × 60 × 9 | 150 h de condução; 33 % das janelas com OBD |

Verificação rápida com limiares à mão (só para ver se os cenários existem, não é uma regra usada em lado nenhum):
~54 % das janelas a ≥ 60 km/h, ~33 % entre 30 e 60, ~15 % lentas sem paragens e só **~5 % de pára-arranca**
(825 janelas). O pára-arranca existe mas é raro: o clustering tem de o conseguir isolar (HDBSCAN ou K maior que 4).

### 3. Modelo: TS2Vec + K-means (feito)

Escolhido o **TS2Vec** (contrastivo; também sugerido pela professora para o tráfego), um por alvo, em `ts2vec.py`
(`04_representacao`), seguido de **K-means** sobre os embeddings (`05_clusters`).

- O TS2Vec aprende sem labels: duas vistas sobrepostas da mesma janela (recortes e máscaras aleatórias) têm de dar
  a mesma representação, e representações diferentes das outras janelas e dos outros instantes, a várias escalas.
  Cada janela fica com um vetor de 320.
- Adaptações ao original: máscara dos passos sem dados (buracos do GPS no tráfego) e recortes sempre dentro da parte
  com dados de cada sequência.
- **Tráfego sem viés de OBD**: os canais OBD são apagados ao acaso em cada vista, de forma independente, por isso
  parte dos pares positivos são "a mesma janela com OBD" e "sem OBD". No primeiro teste, com o dropout igual nas duas
  vistas, um cluster era 100 % veh02/veh03 (NMI com OBD 0.49); com o dropout por vista desceu para 0.05.
- **Tráfego sem viés da amostragem do GPS**: o veh02 regista a cada 2-8 s (só 31 % dos intervalos são de 1 s) e os
  outros a 1 s; na grelha de 1 s a velocidade do veh02 fica linear aos bocados. A `Reamostragem` (`ts2vec.py`) simula
  em metade das vistas um GPS que regista de 1 a 8 s e volta a interpolar (a aceleração e o `parado` são
  recalculados), com a mesma ideia do dropout do OBD.
- **Treino intensivo (GPU)**: vetor de 320 (como no artigo), 128 de dimensão oculta, 8 blocos dilatados, batches de
  256 (mais negativos no contraste), AdamW com learning rate de 1e-3 a 1e-5 (cosine annealing), até 300 épocas com
  early stopping (paciência 30) na perda contrastiva das sessões de validação.
- **K-means** sobre os vetores normalizados, treinado nas sessões de treino, com 100 reinícios. `K_FINAL`: **piso 2**
  (com 3, no 2.º treino completo, `bom` e `razoável` tinham a mesma vibração); **tráfego 10**: com 4 (os cenários da
  professora) o pára-arranca ficava misturado no lento, e com 6-8 as janelas paradas (~1 %) não chegavam para o
  K-means lhes dar um centróide e juntavam-se ao cruzeiro estável; com 10 aparece um cluster de janelas paradas
  (92 % nos embeddings do 2.º treino completo). Os clusters a mais ficam numerados (`urbano fluido 2`) e são a mesma
  classe na API. O `05_clusters` mostra inércia e silhouette de K = 2 a 10.
- **Porque não HDBSCAN** (a professora sugere K-means ou HDBSCAN): com vetores de 320 dimensões e sem reduzir a
  dimensão, as distâncias ficam todas parecidas e muitas janelas saem como ruído.
- Nomes provisórios: piso por vibração média (`bom` / `mau`); tráfego pelos critérios da tabela abaixo, aplicados às
  **medianas** e às **frações de janelas** de cada cluster (`NOMES_TRAFEGO` no `05_clusters`). Até ao 2.º treino
  completo usavam-se as médias, e um cluster com ~10 % de janelas paradas e ~77 % de cruzeiro a ~86 km/h tinha
  `frac_parado` médio 0.16 e saía `pára-arranca`. A classe `parado` existe desde o 3.º treino completo: o cluster
  que o K-means isola com K = 10 são janelas quase só paradas (mediana 1.9 km/h, 78 % do tempo parado), não
  pára-arranca.
- **Confiança** (`confianca.py`): pertença `exp(-d² / T)` aos centróides, somada nos clusters com o mesmo nome, com a
  temperatura `T` calibrada nas sessões de validação. Cada janela é codificada 10 vezes com as perturbações a que o
  encoder foi treinado para ser indiferente (máscara de instantes e dropout; no tráfego também OBD apagado e
  reamostragem do GPS) e `T` é a que torna a pertença mais parecida com a fração de vezes em que a janela fica na
  mesma classe. Antes era 1 / d² (fuzzy c-means com m = 2), que com 320 dimensões fica quase igual em todos os
  clusters (mediana 0.37, máximo 0.45: tudo `unknown` na API). Nos modelos do 2.º treino completo a versão calibrada
  acerta por faixa (ex.: conf 0.55 → concordância 0.60, 0.86 → 0.84) e dá conf ≥ 0.5 a 98 % (piso) e 100 %
  (tráfego) das janelas de validação. Mede a distância à fronteira, não a separação dos clusters (a silhouette).

| Nome | Critério (no cluster) | Assinatura esperada (professora) |
|---|---|---|
| Parado | fração do tempo parado mediana ≥ 50 % | (não está na lista da professora: semáforos, filas paradas, ralenti) |
| Pára-arranca | ≥ 50 % das janelas com ≥ 15 % do tempo parado | velocidade média muito baixa, muitos arranques/travagens, paragens curtas, RPM baixas |
| Lento / congestionado | velocidade mediana < 30 km/h | velocidade baixa mas contínua (~15–30 km/h), poucas paragens, rácio baixo |
| Urbano fluido | 30–60 km/h | paragens ocasionais (semáforos, rotundas) |
| Estrada fluida | 60–80 km/h | (não está na lista da professora: estradas nacionais) |
| Via rápida livre | ≥ 80 km/h | velocidade alta e estável, pouca variância de aceleração, rácio perto de 1 |

**Primeiro teste (CPU, só 3 épocas, modelo pequeno e com a velocidade ainda como canal do piso; serviu para validar
o código e levou às correções acima. Os números finais saem do servidor):**

| | Piso (K = 3) | Tráfego (K = 4) |
|---|---|---|
| Consistência entre sessões (mesma estrada → mesmo cluster) | **0.77** (regras antigas 0.70, acaso 0.57) | — |
| NMI com o veículo (baixo = bom) | 0.02 | 0.12 |
| NMI com "tem OBD" (baixo = bom) | — | 0.05 |
| Silhouette | 0.10 | 0.16 |

- Piso: já mais consistente que as regras, mas o cluster `bom` tem mediana de 84 km/h e o `mau` de 38 km/h: parte do
  agrupamento vinha da velocidade. Corrigido: escala por banda de velocidade e velocidade fora dos canais.
- Tráfego: com K = 4 os clusters saem por faixas de velocidade (27 / 53 / 76 / 113 km/h); o pára-arranca (~8 % das
  janelas com ≥ 15 % do tempo parado) não fica isolado. Com o modelo grande (2 épocas) a silhouette desceu sempre
  com K e o modo automático ficou em 4, com o pára-arranca outra vez misturado: daí K = 6 fixo.

**Primeiro treino completo (servidor, GPU, 2026-11-12; piso K = 3, tráfego K = 6):**

| | Piso | Tráfego |
|---|---|---|
| Consistência entre sessões | 0.79 (regras 0.70, acaso 0.60, **só velocidade 0.88**) | — |
| NMI com o veículo | 0.08 | **0.23** |
| NMI com a banda de velocidade / classe OSM | 0.08 / 0.08 | — |
| NMI com "tem OBD" | — | 0.08 |
| Estabilidade (ARI) | 0.72 | 0.86 |
| Silhouette | 0.05 | 0.04 |

O que correu mal (análise dos `clusters_<alvo>.parquet`), e o que mudou:

- **Piso agrupado pelo comprimento da sequência**: janelas com 24-32 pontos válidos eram 96 % `bom`, com 4-8 só 14 %.
  O vetor de cada janela é o máximo no tempo e mais pontos dão máximos maiores; como as janelas são por distância, o
  comprimento é o regime (autoestrada ~26 pontos, cidade ~9). Daí `bom` a 80 km/h e os outros a 41 km/h, e uma
  classificação só pela velocidade ser **mais** consistente (0.88) que os clusters. `razoável` e `mau` tinham a mesma
  vibração (0.281 / 0.283). **Mudou**: sequências de exatamente `PISO_N_PONTOS` pontos, e o `05_clusters` mede
  também a consistência só pela velocidade (a referência a bater).
- **Tráfego agrupado pelo veículo**: o veh02 tinha clusters só dele (`urbano fluido` 69 % veh02; o veh01 e o veh03
  nunca lá caíam). Não era o OBD (o veh03 tem OBD e comportava-se como o veh01), era a amostragem do GPS (ver o
  ponto acima). **Mudou**: `Reamostragem` no treino.
- **Pára-arranca não isolado**: o cluster com esse nome (1.9 %) era "parado" (mediana 1 km/h, 83 % do tempo parado);
  das 812 janelas com 15-85 % do tempo parado e ≥ 1 paragem, só 14 % caíam nele. Rever depois do novo treino.
- **Clusters fracos**: silhouette 0.04-0.05 e pertença ao cluster mais próximo com mediana 0.38 (piso) e 0.53
  (tráfego): com o `CONF_MIN = 0.6` da API, quase tudo apareceria como `unknown`.

**Segundo treino completo (servidor, GPU L40S, 2026-11-17; piso K = 3 com 8 pontos fixos, tráfego K = 6 com
`Reamostragem`; early stopping às ~290 / ~260 épocas):**

| | Piso | Tráfego |
|---|---|---|
| Consistência entre sessões | 0.733 (regras 0.72, acaso 0.547, **só velocidade 0.88**) | — |
| NMI com o veículo | 0.047 | **0.097** (era 0.23) |
| NMI com a banda de velocidade / classe OSM | 0.048 / 0.042 | — |
| NMI com "tem OBD" | — | 0.046 |
| Estabilidade (ARI) | **0.99** | 0.91 |
| Silhouette | 0.033 | 0.039 |

O comprimento fixo e a `Reamostragem` resolveram o que deviam (o piso já não agrupa pelo comprimento, o tráfego quase
não separa o veh02). O que ainda correu mal, e o que mudou (análise dos `clusters_<alvo>.parquet`):

- **Piso: `bom` e `razoável` eram o mesmo**: vibração −0.30 / −0.24, 79 / 77 km/h, os mesmos veículos; só diferiam
  na média do eixo X (−0.35 / +0.47), provavelmente a inclinação da estrada. Juntando os dois, a consistência
  (0.833) continuava abaixo da velocidade sozinha com as mesmas proporções (0.928; acaso 0.695). **Mudou**: cada eixo
  centrado em cada janela e K = 2.
- **Piso: o `mau` seguia as curvas** quase tanto como a vibração. Entre 40 e 100 km/h (sem o veh02), a fração de
  `mau` subia de 12 % a 76 % com o desvio-padrão da viragem e de 9 % a 79 % com o da aceleração lateral; as rampas
  (`*_link`) eram 71 % `mau`, as outras estradas 30 %. A viragem e a aceleração longitudinal eram canais de
  "contexto", e o encoder usava-as para agrupar; o `mau` tinha também 4x o desvio do jerk (correlação ~0.5 com a
  viragem). **Mudou**: viragem, aceleração e jerk saem dos canais; o acelerómetro perde a parte explicada pelas
  manobras (regressão por sessão); o `05_clusters` mede o NMI com a viragem.
- **Piso: todas as janelas do veh02 eram `mau`**. O veh02 regista a cada ~3.7 s (23 % dos passos de 1 s, contra 91 %
  e 99 % nos outros) e o jerk e as derivadas vinham de passos de 3-5 s. O NMI com o veículo (0.047) não o via, porque
  o veh02 é ~4 % das janelas. **Mudou**: o piso só usa pontos a ≤ 2 s do anterior (quase todas as janelas do veh02
  ficam `unknown`) e o `05_clusters` mede `desvio_veiculo`.
- **Tráfego: o "pára-arranca" era cruzeiro**: mediana 86 km/h, 77 % das janelas sem nenhum tempo parado. Juntava as
  156 janelas quase só paradas com o cruzeiro estável (desvio da velocidade 1.3 km/h, contra 5.0 nas outras janelas
  rápidas); o nome vinha da média de `frac_parado` (0.16). Das 812 janelas de pára-arranca (15-85 % parado, ≥ 1
  paragem), 45 % caíam no `lento`, 30 % no `urbano fluido 2` e 19 % nele. Não é o padding das convoluções nem uma
  direção comum dos vetores (centrar os vetores não muda nada): as janelas paradas são ~1 % e o K-means não lhes dá
  centróide. **Mudou**: nomes pela mediana e pela fração de janelas com paragens, e K = 10 (nos mesmos embeddings
  aparece um cluster 92 % de janelas paradas, sem cruzeiro). O pára-arranca parcial continua no lento: o
  `05_clusters` mede a precisão e o recall do `pára-arranca`.
- **Tráfego: ainda algum efeito do veículo**: a 60-80 km/h o veh02 está 66 % no `urbano fluido 2`, o veh01 27 %.
- **Confiança inútil**: mediana 0.37 e máximo 0.45 nos dois alvos (1 / d² com K clusters em 320 dimensões), 0 % das
  janelas acima do `CONF_MIN = 0.6`. **Mudou**: confiança calibrada (ver o passo 3) e `CONF_MIN = 0.5` na API.
- A perda de validação muito abaixo da de treino (piso 0.02 contra 1.16) é normal: a validação corre em modo de
  avaliação, sem a máscara de instantes nem os aumentos, e duas vistas quase iguais são fáceis de juntar.

**Terceiro treino completo (servidor, GPU L40S, 2026-11-17; piso K = 2 com 4 canais, tráfego K = 10; os clusters
refeitos depois só com o `05_clusters`, com a referência nova do piso e a classe `parado`):**

| | Piso | Tráfego |
|---|---|---|
| Consistência entre sessões | 0.787 (acaso mantendo velocidade e tipo de via 0.717; acaso 0.692; só velocidade 0.922) | — |
| Ganho sobre o acaso mantendo velocidade e tipo de via | **0.248** (regras antigas 0.209) | — |
| NMI com o veículo / `desvio_veiculo` | 0.000 / 0.137 (veh02, só 84 janelas) | 0.088 / 0.297 |
| NMI com a banda de velocidade / classe OSM / viragem | **0.011** / 0.017 / 0.055 | — |
| NMI com "tem OBD" | — | 0.042 |
| Paragens (`parado`): precisão / recall | — | 1.00 / 0.29 |
| Pára-arranca parcial no `pára-arranca` | — | **0** (sem classe própria) |
| Estabilidade (ARI, 100 reinícios) | 0.997 | 0.908 |
| Silhouette | 0.036 | 0.044 |
| Confiança: mediana / conf ≥ 0.5 | 0.94 / 100 % | 1.00 / 99.9 % |

- **Piso**: 13 254 janelas (`bom` 56 %, `mau` 44 %); o veh02 tem só 84 (o resto fica `unknown`) e já não cai todo no
  `mau` (58 %, os outros 44 %). Mediana 70 / 57 km/h (era 79 / 43). O `mau` é vibração: nas janelas com pouca
  viragem a fração de `mau` sobe de 0 % a 74 % com a vibração, e nas de pouca vibração a viragem quase não a muda
  (1-4 %). As janelas com mais viragem continuam mais vezes `mau` (20 % → 74 %, entre 40 e 100 km/h) porque também
  têm mais vibração: não se sabe quanto é piso das curvas e quanto é manobra que a regressão não tirou. O empedrado é
  73 % `mau` (51 % nas outras janelas às mesmas velocidades; só 70 janelas). As labels das regras concordam: `poor`
  86 % `mau`, `good` 75 % `bom`. Os dois clusters são um corte de um contínuo de vibração (silhouette 0.036), não
  dois grupos naturais. Mais consistentes por estrada que as regras antigas (ganho 0.248 contra 0.209).
- **Tráfego**: as 156 janelas quase só paradas estão todas no `parado` (2.2 % das janelas, mediana 1.9 km/h) e o
  cruzeiro estável tem cluster próprio (93 % num cluster `via rápida livre`). Classes juntas: `urbano fluido` 55 %
  (30-57 km/h; também 75 % das janelas a 60-80 km/h: não há `estrada fluida`), `via rápida livre` 34 %, `lento` 8 %,
  `parado` 2 %. O pára-arranca parcial (812 janelas, 15-85 % parado) vai 40 % para `urbano fluido`, 37 % para
  `lento` e 19 % para `parado`. À mesma velocidade os veículos caem quase sempre nas mesmas classes (o
  `desvio_veiculo` alto é onde cada um conduz: o veh03 tem 53 % das janelas acima de 100 km/h); a 80-100 km/h o veh01
  é `via rápida livre` em 89 % e os outros em 61 %.
- **Confiança calibrada**: no piso a confiança e a concordância medida batem certo em todas as faixas (0.55 / 0.55,
  0.65 / 0.65, 0.75 / 0.74, 0.85 / 0.84, 0.97 / 0.97). No tráfego quase tudo fica perto de 1: o encoder quase nunca
  muda a classe de uma janela com as perturbações (concordância média 0.97).
- **Mudou depois** (só `05_clusters`): a referência do piso passou da velocidade sozinha para o acaso mantendo
  velocidade e tipo de via; o cluster das janelas paradas chama-se `parado` (antes `pára-arranca`); a estabilidade
  usa os 100 reinícios do K-means final (com 10, metade das seeds não isolava as janelas paradas e o ARI do tráfego
  dava 0.80).

### 4. Avaliação (sem labels): feita no `05_clusters`

- **Piso: consistência entre sessões** (métrica principal): para cada `osm_way` percorrida em ≥ 2 sessões, a fração
  de sessões que concordam com o cluster mais comum dessa estrada. A **referência a bater** é o acaso mantendo a
  banda de velocidade e a classe da estrada (os clusters baralhados só dentro de cada grupo: o que se teria se o
  cluster só dependesse delas), e `ganho_consistencia` = (consistência − referência) / (1 − referência); o mesmo
  para as regras antigas (`ganho_regras`, com a sua própria referência), o que compara os dois mesmo com proporções
  de classes diferentes. Também o acaso simples e uma classificação **só pela velocidade** (quantis com as mesmas
  proporções), como contexto. Até ao 3.º treino completo a referência era a velocidade sozinha, porque os clusters a
  seguiam; com clusters quase independentes da velocidade (NMI 0.011) ela mede quão constante é a velocidade numa
  estrada (0.92), não o piso.
- **Independência do veículo**: NMI entre cluster e veículo (nos dois alvos) e, no tráfego, entre cluster e "tem OBD";
  `desvio_veiculo`, a maior diferença entre a fração de uma classe num veículo e em todas as janelas (o NMI não vê
  um veículo pequeno todo numa classe).
- **Piso não é velocidade, tipo de via nem curvas**: NMI entre cluster e banda de velocidade, classe OSM e quintil
  da viragem (desvio-padrão da taxa de viragem na janela).
- **Tráfego**: precisão e recall das classes de paragens (`parado` + `pára-arranca`) em relação às janelas com
  ≥ 15 % do tempo parado (`paragens_*`), e a fração do pára-arranca parcial (15-85 % parado, ≥ 1 paragem) que cai
  no `pára-arranca` (`paraarranca_recall`).
- **Estabilidade**: ARI médio entre K-means com 5 seeds diferentes, cada um com os 100 reinícios do K-means final.
  Com só 10 reinícios metade das seeds não isolava as janelas paradas (as de menor inércia isolam sempre), e o ARI
  subestimava a estabilidade do modelo guardado.
- Silhouette e inércia para K = 2 a 10.
- **Confiança**: temperatura, erro da calibração, confiança mediana e fração de janelas com conf ≥ `CONF_MIN`, e a
  tabela de fiabilidade (por faixa de confiança, a concordância medida) no `05_clusters`.
- Sanidade: no piso, superfície OSM por cluster; no tráfego, perfil de cada cluster, classe OSM da estrada, hora do
  dia e mapa.
- Por fazer: um pequeno conjunto rotulado à mão para validar no fim.

### 5. Hiperparâmetros: opcional, depois do primeiro treino completo

Não é preciso para começar: os valores atuais seguem o artigo do TS2Vec, ajustados a sequências curtas. Sem labels
não há F1 para otimizar; uma procura teria de otimizar as métricas do passo 4, e com cuidado: a consistência sozinha
engana (K = 1 dá consistência 1). Se a equipa quiser, depois de ver os resultados do servidor:

- objetivo do piso: consistência entre sessões − acaso, com NMI com o veículo baixo;
- objetivo do tráfego: silhouette, com NMI com o veículo e com o OBD baixos;
- parâmetros: `K_FINAL`, `TRAFEGO_JANELA_S` (30 / 60 / 120 s, o intervalo da professora), `DIM_SAIDA`,
  `PROFUNDIDADE`, `LR`.

### 6. Por fazer

- Front end: passar a usar só `road_condition` e `traffic_flow` (a API já não tem `road_group`, `surface_type` nem
  `speed_compliance`) e as classes novas do tráfego (ver "Previsões").

## Riscos

- O acelerómetro a ~1 Hz pode não ter informação suficiente sobre o piso; se nenhum modelo passar a
  consistência entre sessões, o limite são os dados, não o modelo.
- **O piso pode misturar-se com a velocidade, o tipo de via ou a condução** (aconteceu no primeiro teste, no primeiro
  treino completo pelo comprimento das sequências e no segundo pelas curvas e pela inclinação): escala por banda de
  velocidade, velocidade e manobras fora dos canais, comprimento fixo, acelerómetro sem manobras e centrado por janela.
  Confirmar com a consistência só pela velocidade e com o NMI com a banda de velocidade, a classe OSM e a viragem
  (`avaliacao.csv`).
- **O veh02 quase não tem piso**: regista a cada 2-8 s e o piso só usa amostragem regular. Se a box dele passar a
  registar a 1 s, volta a entrar sozinho.
- Poucos veículos e muito desequilibrados: a normalização por veículo é obrigatória.
- **OBD só em 2 dos 3 veículos**: mitigado com o dropout dos canais OBD por vista (ver passo 3); verificar sempre o NMI
  com "tem OBD". Se subir: treinar só com os canais GPS + rácio e usar o OBD apenas para interpretar os clusters.
- Sem posição do acelerador: a distinção ralenti / subida fica só com RPM e carga do motor.
- O pára-arranca é raro (~5 % das janelas): com K = 10 as janelas paradas ficam isoladas (`parado`), mas o
  pára-arranca parcial (15-85 % parado) divide-se entre `lento` e `urbano fluido` (`paraarranca_recall` 0). Opções:
  janelas de tráfego mais longas (`TRAFEGO_JANELA_S = 120`, treinar outra vez) ou K maior (só
  `python run_pipeline.py --desde clusters`).
