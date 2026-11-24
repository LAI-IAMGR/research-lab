# Como funciona o pipeline não supervisionado

![Pipeline: export → sessões → features → TS2Vec e GRU → K-means → benchmark → road profile → API](pipeline.svg)

Dois alvos, cada um com os seus sinais (indicação do professor: o tráfego não pode usar os dados do piso):

| Alvo | Classes (as da API) | Decidido por | Sinal |
|---|---|---|---|
| `road_condition` | `good`, `poor` (`fair` com K = 3) | segmento de 200 m, com todas as sessões que o percorreram | acelerómetro |
| `traffic_flow` | `stopped`, `stop_and_go`, `slow`, `urban_flow`, `road_flow`, `highway_flow` | segmento × tipo de dia × hora, com todas as sessões | velocidade, limite, OBD |

Não há labels para nenhum. Dois modelos aprendem como são as janelas (TS2Vec e GRU autoencoder), o K-means agrupa
as janelas parecidas, cada grupo recebe uma classe pelo que as suas janelas têm em comum, e um benchmark escolhe
o modelo que a API usa. A classe final é sempre **da estrada** (todas as sessões), nunca de uma viagem só.

## Passos

| # | Passo | Pasta | Lê | Escreve |
|---|---|---|---|---|
| 1 | ingestion | `ingestion/` | `shared/datasets/raw/*.csv` | (em memória) |
| 2 | sessions | `sessions/` | registos, `shared/datasets/osm_cache/` | `shared/datasets/janelas/` |
| 3 | clean | `cleaning/` | `pontos.parquet`, `janelas_dataset.csv` | `artifacts/sequences/train/` + `normalization.json` |
| 4 | (roads) | `roads/` | metadados das sequências | segmentos cobertos, held-out, oversampling, road profile, padrão de tráfego |
| 5 | train | `training/` | sequências de treino | `artifacts/models/encoder_<alvo>_<modelo>.pt`, `artifacts/embeddings/` |
| 6 | cluster | `clustering/` | embeddings | `artifacts/models/clusters_<alvo>_<modelo>.joblib`, `artifacts/clusters/` |
| 7 | evaluate | `evaluation/` | atribuições dos clusters | `results/`, `artifacts/models/selected_models.json` |
| 8 | predict | `inference/` | tudo o anterior | `shared/datasets/previsoes/previsoes_nao_supervisionado.csv`, `traffic_profile.csv` |
| 9 | explain | `evaluation/explain.py` | encoders, K-means, atribuições | `results/explain_*` |

`python pipeline.py run` corre 2 → 9 (o explain fica no fim: se falhar, o ficheiro da API já foi escrito). Todos os números ajustáveis estão em [`config.py`](../config.py); todos os
caminhos em [`paths.py`](../paths.py).

### 1. Ingestion

A fonte é o **export de sessões do servidor** (`all_sessions_*.csv` em `shared/datasets/raw/`, fora do git: tem
centenas de MB). Tem as colunas de telemetria de `shared/docs/telemetry_csv_fields.md` e as sessões do servidor
(`session_id`, `session_type`). Só se leem as colunas precisas: `device_name` (nomes reais dos condutores) e
`session_note` nunca chegam a ser lidos, por isso não podem aparecer em nenhum ficheiro nem na API. Removem-se os
registos com IMEI inválido (ex.: `0`) e as leituras repetidas (o tracker reenvia o que guardou offline, e os exports
cumulativos repetem-se uns aos outros).

O export de 2026-11-23 cobre 2026-07-01 a 2026-11-23: 832 909 registos, 10 veículos (os 3 antigos e 7 novos),
888 viagens. Contém 99,6 % dos registos dos antigos CSVs diários (`brutos/`), que foram apagados.

### 2. Sessions

- **Viagens**: uma viagem é uma sessão `trip` do servidor, tal como vem (as paragens e pausas lá dentro ficam). As
  sessões `stop` são heartbeats de carro estacionado e são ignoradas. Cada viagem recebe um `session_id` inteiro
  (o tipo da API), numerado pela hora de início, para os ids não mudarem quando um export novo junta viagens.
- **Estradas**: cada ponto em movimento fica com a estrada OSM mais próxima até 30 m, com uma penalização quando o
  rumo do carro não é o da estrada (um viaduto não rouba os pontos da autoestrada). Os tiles vêm do Overpass uma vez
  e ficam em `osm_cache/`.
- **Segmentos de estrada**: cada OSM way é cortada em troços fixos de **200 m** (`<way id>:<índice>`). As janelas
  começam onde cada viagem começa, por isso duas viagens nunca dão as mesmas janelas; os segmentos não mudam, e são
  o que "a mesma estrada noutro dia" quer dizer em tudo o que vem a seguir.
- **Janelas**: 100 m (urbano), 300 m (estrada) ou 850 m (autoestrada) pela velocidade suavizada, uma estrada por
  janela, nunca através de uma pausa > 300 s. São as linhas que a API serve.
- **Labels das regras** (da abordagem supervisionada), só para comparar: `road_condition`, `traffic_flow` e
  `anomaly` (`<alvo>_label` na API).

### 3. Clean: as features de que os clusters são feitos

**Estado do piso**: uma sequência por janela, **8 pontos × 4 canais**: acelerómetro X, Y, Z e o seu módulo. Só os 8
pontos centrais acima de 20 km/h com ≤ 2 s entre eles. Cada eixo fica só com a vibração da estrada:

1. menos a sua mediana na sessão: gravidade e montagem da caixa;
2. menos a sua regressão, por sessão, na aceleração longitudinal e lateral do ponto **e dos pontos vizinhos** (o
   anterior e o seguinte): travagens e curvas. Os vizinhos porque o GPS descreve o passo que acaba no ponto (meio
   passo atrás do acelerómetro) e a caixa abana à entrada e à saída das curvas; sem eles, no 5.º treino as janelas
   `poor` viravam ~3× mais que as `good`. Opcional (desligado): deixar de fora as janelas que viram demasiado
   (`max_turn_rate_std_dps`), se o passo explain mostrar que o `poor` continua a seguir as curvas;
3. a dividir pelo seu IQR no veículo e banda de 20 km/h (só sessões de treino): carros e velocidades comparáveis;
4. menos a sua média na janela: inclinação e curvas longas não são vibração.

Velocidade, viragem, aceleração longitudinal e jerk **não** entram: de cada vez que entraram, os clusters seguiram-nos
(ver o research log). Ficam nos metadados para o verificar.

**Tráfego**: **janelas de 60 s a cada 30 s, 60 passos × 9 canais**, numa grelha de 1 s com as paragens:

| Canal | Para quê |
|---|---|
| `speed_kmh` | velocidade média e oscilações |
| `limit_ratio` = velocidade / limite OSM (cortado a 2), `has_limit` | 40 km/h é normal numa rua e fila numa autoestrada |
| `accel_long_ms2` | frequência de arranques e travagens |
| `stopped` | % de tempo parado, paragens curtas |
| `rpm`, `engine_load_pct`, `speed_obd_kmh`, `has_obd` | ralenti num semáforo vs esforço a baixa velocidade (nem todos os veículos têm OBD) |

O acelerómetro nunca entra. Um resumo legível de cada janela (velocidade, paragens, arranques…) serve só para dar
nome aos clusters. Split: 20 % das sessões de cada veículo para validação; todas as estatísticas vêm só das sessões
de treino e ficam guardadas para a inferência.

### 4. Roads: dados suficientes, held-out, oversampling

- **Cobertura**: uma sequência só entra no treino e na classificação se o seu segmento foi percorrido em **≥ 3
  sessões** (`RoadDataRule`, por alvo). Três porque, com três ou mais, uma viagem estranha é vencida pela mediana.
- **Held-out**: **20 %** dos segmentos cobertos nunca entram no treino de nenhum modelo; são as estradas de teste do
  benchmark. A escolha é um hash do id do segmento, por isso um segmento continua held-out quando entram dados novos.
- **Oversampling**: cada sequência coberta é sorteada com peso `n_janelas(segmento) ** -0.5`: um segmento com 4× mais
  janelas é sorteado 2× mais, não 4×. Uma sequência sorteada duas vezes para o mesmo batch fica uma vez (seria um
  falso negativo no contraste). O K-means do tráfego usa os mesmos pesos.

Com o export de 2026-11-23 (807 viagens com movimento, 46 966 janelas):

| | Sequências | Em segmentos com ≥ 3 sessões | Segmentos cobertos |
|---|---|---|---|
| estado do piso | 27 688 | 73,1 % | 2 686 |
| tráfego | 29 510 | 67,4 % | 1 759 |

O veh01 passou de ~88 % para 42 % das sequências do piso: os 7 veículos novos já equilibram os dados.

### 5. Train: dois modelos

**TS2Vec** (Yue et al., AAAI 2022), contrastive learning: dois recortes aleatórios sobrepostos da mesma janela têm de
dar o mesmo vetor nos instantes em comum, e vetores diferentes das outras janelas do batch e dos outros instantes, a
várias escalas. Projeção linear para 128 → 8 blocos convolucionais dilatados → 320 por instante → máximo no tempo →
**um vetor de 320 por janela**.

- Piso: **road pairs**, o mesmo segmento noutra sessão também é par positivo (perda InfoNCE extra, peso 0,5). O que
  se mantém entre dias é a estrada; o que muda é o condutor, o carro e o dia.
- Tráfego: os canais OBD são apagados ao acaso em cada vista e metade das vistas é reamostrada como um GPS que regista
  de 1 a 8 s, para o modelo deixar de distinguir os carros.

**GRU autoencoder**, reconstrução: um GRU bidirecional (2 camadas, 128) lê a janela e resume-a num vetor de 320 (o
mesmo tamanho, para o K-means comparar igual com igual); um segundo GRU tem de reconstruir a janela inteira só a
partir desse vetor. 20 % dos instantes são escondidos à entrada (denoising) e, no tráfego, o mesmo ruído do TS2Vec;
o alvo é sempre a janela limpa, por isso o vetor não pode depender do ruído. O erro conta só nos instantes reais.

Os dois: AdamW, learning rate de 1e-3 a 1e-5 (cosine), até 300 epochs, early stopping (paciência 30) na perda das
sessões de validação, as mesmas sequências e o mesmo oversampling. A validação mede a mesma tarefa que o treino, com
o mesmo ruído (máscaras, dropout, augmentation), sorteado sempre da mesma forma; só os road pairs ficam de fora.

### 6. Cluster

K-means sobre os vetores de norma 1 de cada modelo (100 reinícios):

- piso, **K = 2 ou 3**, treinado em **road profiles**: um vetor por segmento (média das janelas de cada sessão, depois
  média das sessões), por isso os clusters são de estradas e não de viagens. Nomes pela vibração média:
  `good` < (`fair` <) `poor`;
- tráfego, **K de 6 a 16**, treinado nas janelas com oversampling, nomes pelas medianas de cada cluster, por esta
  ordem: `stopped` (tempo parado mediano ≥ 50 %), `stop_and_go` (≥ 50 % das janelas com ≥ 15 % parado), `slow`
  (< 30 km/h), `urban_flow` (< 60), `road_flow` (< 80), `highway_flow`. K ≥ 6 para haver um centróide por classe,
  e mais para as janelas paradas (~2 %) poderem ter o seu.

**Escolha do K**, por alvo e modelo: as estradas de treino são divididas em 2 folds por segmento (hash do id, como o
held-out); para cada K candidato, o K-means é treinado num fold e medido no outro com a **mesma pontuação do
benchmark** (ganho de consistência entre sessões), e vice-versa. Ganha o K com maior ganho médio entre os que não
seguem o veículo (NMI ≤ 0,15); em empate, o menor. Não pela silhouette: com vetores de 320 dimensões fica entre 0,03 e
0,15 para quase todos os K, e onde sobe (tráfego, K = 2: parado vs em movimento) há menos clusters do que classes.
Nem nos segmentos held-out: ficam para o benchmark medir o K escolhido sem ter ajudado a escolhê-lo.
`results/k_selection.csv` e `figures/k_selection.png` mostram inércia, silhouette e o ganho de cada K.

**Confiança** (`_conf` da API): pertença `exp(−d² / T)` aos centróides, somada por classe, com `T` calibrada para que
conf 0,7 queira dizer "a janela mantém a classe em ~70 % das perturbações que o modelo aprendeu a ignorar".

### 7. Evaluate e benchmark

Métricas sem labels, por alvo e modelo (`results/evaluation_<alvo>.csv`): consistência entre sessões face ao acaso
com a mesma velocidade e tipo de via, NMI com veículo, velocidade, tipo de via e viragem, `vehicle_deviation`,
robustez do road profile (quantas viagens discordam da sua estrada, quanto muda ao tirar uma sessão), recall das
paragens no tráfego, fiabilidade da confiança.

**Benchmark** (`results/benchmark.csv`): para cada alvo, nos segmentos **held-out**, ganha o modelo com maior ganho de
consistência entre sessões face ao acaso:

- piso: mesmo segmento, sessões diferentes → mesma classe? Acaso: classes baralhadas dentro da mesma banda de
  velocidade, tipo de via **e banda de viragem** (quintil do desvio da taxa de viragem). Sem a viragem, uma estrada
  com curvas dava sempre `poor` e isso contava como consistência; `evaluation_road_condition.csv` mostra os dois
  ganhos (`consistency_gain` e `consistency_gain_without_turning_control`);
- tráfego: mesmo segmento, tipo de dia e hora, sessões diferentes → mesma classe? Acaso: baralhadas dentro da hora.

Um modelo com NMI com o veículo > 0,15 é desqualificado; em empate ganha o TS2Vec. O vencedor de cada alvo fica em
`artifacts/models/selected_models.json` e é o que o `predict` usa.

Cada alvo tem também uma linha **`rules`**, medida da mesma forma mas sem modelo: as labels antigas das regras no
piso, e no tráfego os mesmos limiares dos nomes dos clusters aplicados a cada janela. Nunca ganha; é a fasquia
(coluna `beats_rules`). As classes do tráfego são definidas por esses limiares, por isso um modelo que não os bate
não acrescenta nada com o seu encoder.

### 8. Predict

As sequências são refeitas com todos os dados **com as estatísticas do treino** (o passo recusa correr se uma
constante da limpeza mudou), codificadas pelo modelo vencedor e atribuídas ao seu K-means.

- **Estado do piso = road profile**: por segmento, média das janelas de cada sessão, depois a mediana entre sessões de
  cada probabilidade. Cada janela da API recebe a classe do seu segmento principal, mesmo sem sequência própria.
- **Tráfego = padrão da estrada**: mediana das sessões no segmento × tipo de dia (dia útil / sábado / domingo) × hora;
  com menos de 3 sessões nesse intervalo, segmento × hora; senão, o segmento todo o dia; senão `unknown`. Cada janela
  da API recebe o padrão da janela de tráfego de 60 s da mesma viagem que mais se sobrepõe. Fica mais fino sozinho à
  medida que entram dados.

Com o export de 2026-11-23: o estado do piso tem classe em 60,1 % das 46 966 janelas da API (46 % antes, com os CSVs
diários) e o tráfego em 81,7 %. Das janelas com tráfego, 11 181 já usam segmento × tipo de dia × hora, 2 224 segmento
× hora e 24 978 o segmento todo o dia; o `traffic_profile.csv` tem 3 806 intervalos de estrada. O road profile muda a
classe que a própria viagem teria dado em 25 % das janelas (piso) e o padrão de tráfego em 18,5 %.

O ficheiro da API mantém as colunas de sempre (a API não muda) e junta algumas que ela ainda ignora:
`road_segment_id`, `road_condition_sessions`, `road_condition_window_pred` (a classe desta viagem só),
`traffic_flow_pattern_level`, `traffic_flow_sessions`, `traffic_flow_window_pred`. O `traffic_profile.csv` tem o
tráfego típico de cada segmento e intervalo de tempo, para a API vir a servir.

### 9. Explain: o que os clusters seguem

Três verificações, para cada alvo e modelo (`results/explain_*`):

| Pergunta | Como | Ficheiro |
|---|---|---|
| Que entradas o encoder usa? | **Channel ablation**: baralha um canal (ou grupo: eixos, OBD) entre janelas, codifica outra vez e conta as janelas que mudam de cluster. Um canal ignorado não muda nenhuma. | `explain_channel_ablation.csv` |
| Que features legíveis explicam os clusters? | **Modelo substituto**: gradient boosting que aprende o cluster de cada janela a partir de velocidade, viragem, jerk, veículo, …, nas estradas de treino. A balanced accuracy nas held-out diz quanto essas features explicam; a queda quando se baralha uma feature (ou um papel inteiro) diz quanto o modelo precisa dela. Uma árvore de profundidade 3 diz o mesmo em regras. | `explain_surrogate.csv`, `explain_importance.csv`, `explain_tree_<alvo>_<modelo>.txt` |
| O `poor` segue as curvas? | **Bandas de viragem** (só piso): em cada quintil da viragem, a parte de cada classe, a vibração e o jerk por classe, e o ganho de consistência dentro da banda. | `explain_turning_bands.csv` |

Cada feature tem um papel: **signal** (o que a classe deve descrever: vibração e jerk no piso; velocidade, paragens,
arranques e travagens no tráfego), **confound** (não pode mandar: veículo, velocidade e viragem no piso; veículo e
leituras OBD no tráfego) e **context** (pode acompanhar por boas razões: tipo de via, hora). O jerk é calculado dos
mesmos eixos que o encoder do piso vê, por isso é um resumo da entrada e não uma causa à parte.

Como ler:

- importância do papel `confound` grande → os clusters seguem o que não devem (ex.: viragem no piso);
- balanced accuracy do substituto baixa → as features legíveis não explicam os clusters (o encoder usa outra coisa);
- nas bandas de viragem, se o `poor` continua a vibrar mais que o `good` e o ganho continua positivo dentro de cada
  banda, a classe é da estrada; se a parte de `poor` sobe com a banda e o ganho dentro das bandas é ~0, segue as
  curvas e vale a pena ligar `max_turn_rate_std_dps`.

## Porque é que a classe é da estrada e não da viagem

Antes, a classe de cada janela vinha só dessa janela, ou seja, de uma viagem. Nos clusters do 3.º treino na GPU
(dados até 2026-10-16), em segmentos de 200 m percorridos em ≥ 3 sessões (1 199 segmentos, 7 551 passagens):

- **21 %** das passagens discordavam da maioria das outras sessões no mesmo segmento, e 68 % dos segmentos tinham
  pelo menos uma: a classe de uma estrada dependia do dia em que se olhava;
- as passagens que chamavam `poor` a uma estrada `good` eram mais bruscas: no mesmo segmento, **jerk maior em 84 %**
  dos casos e aceleração longitudinal maior em 67 %, à mesma velocidade (70 vs 69 km/h). É o "o condutor fez uma
  asneira nesse dia";
- com a mediana das sessões, **tirar uma sessão qualquer muda a classe de só 5 %** dos segmentos.

Com 200 m e ≥ 3 sessões ficavam cobertas 63 % das sequências do piso e 61 % das de tráfego; com o padrão do tráfego,
o nível segmento × tipo de dia × hora cobria 16 % das janelas, segmento × hora 22 %, o segmento ~67 %.

## Meteorologia: não é precisa aqui (por agora)

Investigada com a [API histórica do Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api): grátis, sem
API key, precipitação horária para qualquer coordenada desde 1940 (reanálise ERA5, ~5 dias de atraso; uso não
comercial, < 10 000 pedidos/dia). A API aberta do IPMA só tem as observações das últimas 24 h.

Até 2026-10-16 só **31 de 610 sessões (5 %)** foram à chuva (≥ 0,2 mm/h), e a chuva não mudou nada: nos 389 segmentos
com uma passagem à chuva e ≥ 2 a seco, as passagens à chuva eram `poor` em 37,2 % dos casos e as a seco em 38,8 %; no
tráfego, as mesmas proporções de classes e a mesma velocidade média (61,2 vs 61,0 km/h).

Por isso a meteorologia não é entrada dos modelos nem aparece no produto. Só faria sentido aqui se a chuva fizesse as
estradas parecer piores (aí o road profile deixaria de fora as passagens à chuva). Voltar a verificar quando os dados
cobrirem uma estação de chuva:

```bash
python pipeline.py weather      # -> results/weather_check.csv (precisa de internet; só envia células de ~25 km e horas)
```

## Histórico

O que foi tentado antes e porque é que cada escolha acima foi feita: [research_log.md](research_log.md).
Todas as decisões numa lista: [decisoes.md](decisoes.md).
