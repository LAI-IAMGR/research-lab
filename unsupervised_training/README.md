# Treino não supervisionado

Objetivo: os modelos aprendem sozinhos a estrutura dos dados e as classes saem daí, só para dois alvos:

- **road_condition**: estado do piso (ex.: bom / razoável / mau)
- **traffic_flow**: estado do tráfego (ex.: pára-arranca / lento / urbano fluido / via rápida livre)

Só modelos de deep learning. Os outros alvos da abordagem supervisionada (`road_group`, `surface_type`,
`speed_compliance`) ficam de fora.

> Estado: **pipeline completo: dados → sequências → TS2Vec → K-means.** Testado aqui em CPU com 3 épocas; o treino
> completo corre no servidor com GPU. O `prever.py` dá cluster às janelas novas para a API (ver "Previsões"). Falta:
> procura de hiperparâmetros (opcional, ver abaixo).

## Como correr

Dentro desta pasta, no environment `iamgr` (precisa do `pyarrow`, já no `environment.yaml`):

- python run_pipeline.py --desde sessoes --treino (tudo menos o fetch: sessões, pontos, sequências, TS2Vec, clusters)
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
| `datasets/processados/<alvo>_embeddings.npy` | `04_representacao` | um vetor de 128 por janela |
| `resultados/clusters_<alvo>.parquet`, `perfil_<alvo>.csv`, `avaliacao.csv`, `escolha_k.csv`, `graficos/` | `05_clusters` | cluster de cada janela, perfil e avaliação |
| `models/kmeans_<alvo>.joblib`, `models/normalizacao.json` | `05_clusters` | K-means, nome de cada cluster e as estatísticas do `03_limpeza` com que o encoder foi treinado (para o `prever.py`) |
| `datasets/prever/` | `03_limpeza` em modo prever | sequências dos dados novos, com a normalização do treino |
| `../shared/datasets/previsoes/previsoes_nao_supervisionado.csv` | `prever.py` | todas as janelas, com o piso e o tráfego por clusters (para a API) |

### Previsões (para a API)

Depois do treino (o `05_clusters` guarda o K-means e a normalização em `models/`; com um encoder já treinado basta
`python run_pipeline.py --desde clusters`):

- python run_pipeline.py --prever (dados novos: fetch, sessões e sequências com a normalização **do treino**, em `datasets/prever/`)
- python ../supervised_training/prever.py --modelos models_producao (a base: todas as janelas, `road_group` e `surface_type`)
- python prever.py (escreve `../shared/datasets/previsoes/previsoes_nao_supervisionado.csv`)
- na API: uv run python -m scripts.load_janelas --csv ../research-lab/shared/datasets/previsoes/previsoes_nao_supervisionado.csv --replace

A saída é o `previsoes.csv` do supervisionado com o `road_condition_*` substituído pelo cluster do piso
(`good` / `fair` / `poor`, `unknown` nas janelas sem sequência de piso) e colunas novas `traffic_flow_pred`,
`_conf` e `_modelo`: cada janela fica com o cluster da janela de tráfego de 60 s da mesma sessão que mais se sobrepõe no tempo.
O `_conf` é a pertença ao cluster (o K-means não dá probabilidades; ver o `prever.py`). A API ignora colunas que não
conhece: para mostrar o tráfego tem de ganhar as colunas `traffic_flow_pred` / `_conf` / `_modelo` no modelo `Janela`.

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
| Gravidade e orientação da caixa no acelerómetro (as regras usavam o módulo bruto) | o módulo bruto mistura gravidade, montagem e vibração | **ajustada**: tira-se a mediana de cada eixo por sessão e escala-se pelo IQR de cada veículo **e banda de velocidade de 20 km/h** (só sessões de treino) |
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
Canais: aceleração dinâmica X/Y/Z e módulo, jerk (escalados por veículo e banda de velocidade); aceleração
longitudinal e taxa de viragem como **contexto** (explicam a parte da aceleração que vem de travar e curvar).
A velocidade **não** entra (fica nos metadados para verificar).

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
- **K-means** sobre os vetores normalizados, treinado nas sessões de treino, com 100 reinícios. `K_FINAL`: piso 3;
  **tráfego 6**: com 4 (os cenários da professora) o pára-arranca ficava misturado no lento, e a silhouette desce
  sempre com K (a escolha automática, `"auto"`, ficava sempre no mínimo). Com 6 há espaço para ele se separar; os
  clusters a mais ficam numerados (`urbano fluido 2`) e juntam-se na interpretação. O `05_clusters` mostra inércia e
  silhouette de K = 2 a 10.
- **Porque não HDBSCAN** (a professora sugere K-means ou HDBSCAN): com vetores de 320 dimensões e sem reduzir a
  dimensão, as distâncias ficam todas parecidas e muitas janelas saem como ruído.
- Nomes provisórios: piso por vibração média (`bom` / `razoável` / `mau`); tráfego pelos critérios da tabela
  abaixo, aplicados à média de cada cluster (`NOMES_TRAFEGO` no `05_clusters`).

| Nome | Critério | Assinatura esperada (professora) |
|---|---|---|
| Pára-arranca | ≥ 15 % do tempo parado ou ≥ 1 paragem por janela | velocidade média muito baixa, muitos arranques/travagens, paragens curtas, RPM baixas |
| Lento / congestionado | < 30 km/h | velocidade baixa mas contínua (~15–30 km/h), poucas paragens, rácio baixo |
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

### 4. Avaliação (sem labels): feita no `05_clusters`

- **Piso: consistência entre sessões** (métrica principal): para cada `osm_way` percorrida em ≥ 2 sessões, a fração
  de sessões que concordam com o cluster mais comum dessa estrada; comparada com a das regras antigas, com o acaso
  (clusters baralhados) e com uma classificação **só pela velocidade** (quantis com as mesmas proporções). A mesma
  estrada é percorrida a velocidades parecidas, por isso a velocidade sozinha já é consistente: os clusters do piso só
  mostram algo para além dela se a baterem.
- **Independência do veículo**: NMI entre cluster e veículo (nos dois alvos) e, no tráfego, entre cluster e "tem OBD".
- **Piso não é velocidade nem tipo de via**: NMI entre cluster e banda de velocidade e entre cluster e classe OSM.
- **Estabilidade**: ARI médio entre K-means com 5 seeds diferentes.
- Silhouette e inércia para K = 2 a 10.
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

- API: colunas `traffic_flow_pred` / `_conf` / `_modelo` no modelo `Janela` (ver "Previsões").

## Riscos

- O acelerómetro a ~1 Hz pode não ter informação suficiente sobre o piso; se nenhum modelo passar a
  consistência entre sessões, o limite são os dados, não o modelo.
- **O piso pode misturar-se com a velocidade ou com o tipo de via** (aconteceu no primeiro teste e, pelo comprimento
  das sequências, no primeiro treino completo): escala por banda de velocidade, velocidade fora dos canais e
  comprimento fixo. Confirmar com a consistência só pela velocidade e com o NMI com a banda de velocidade e com a
  classe OSM (`avaliacao.csv`).
- Poucos veículos e muito desequilibrados: a normalização por veículo é obrigatória.
- **OBD só em 2 dos 3 veículos**: mitigado com o dropout dos canais OBD por vista (ver passo 3); verificar sempre o NMI
  com "tem OBD". Se subir: treinar só com os canais GPS + rácio e usar o OBD apenas para interpretar os clusters.
- Sem posição do acelerador: a distinção ralenti / subida fica só com RPM e carga do motor.
- O pára-arranca é raro (~5–8 % das janelas): se com K = 6 continuar misturado, subir K em `K_FINAL` e correr só
  `python run_pipeline.py --desde clusters` (não volta a treinar).
