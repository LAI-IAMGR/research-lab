# Decisões

Todas as decisões do pipeline não supervisionado: o que se decidiu, porquê (com os números medidos) e onde está no
código. As constantes estão em [`config.py`](../config.py). Decididas em 2026-11-23, salvo indicação.

## Dados

**D1 · Fonte única: o export de sessões do servidor.**
`shared/datasets/raw/all_sessions_*.csv`, adicionado à mão (já não há fetch: o servidor deixou de servir os logs).
O export de 2026-11-23 tem 832 909 registos de 2026-07-01 a 2026-11-23, 10 veículos e 888 viagens, e contém 99,6 % dos
registos dos antigos CSVs diários; esses CSVs (`brutos/`) foram apagados. A pasta `raw/` está fora do git (690 MB;
o GitHub recusa ficheiros com mais de 100 MB). Os exports são cumulativos: podem ficar vários, os repetidos saem.
*Onde*: `paths.raw_dir`, `ingestion/raw_telemetry.py`, `.gitignore`.

**D2 · Viagem = sessão `trip` do servidor, tal como vem.**
As regras do export são a fonte principal. As paragens e pausas dentro de uma viagem ficam nela (uma viagem tinha
20 min de pausa); as sessões `stop` (heartbeats de carro estacionado, sem movimento) são ignoradas. A regra antiga
(pausa > 300 s, ≥ 500 m) dava quase as mesmas viagens (18 de 21 iguais no export parcial) e saiu.
*Onde*: `sessions/trips.py`.

**D3 · Uma janela nunca atravessa uma pausa > 300 s.**
Consequência técnica de D2: sem isto, uma janela podia juntar o antes e o depois de uma paragem de 20 min.
*Onde*: `SessionConfig.max_pause_s`, `sessions/windows.py`.

**D4 · Privacidade: `device_name` e `session_note` nunca são lidos.**
`device_name` tem os nomes reais dos condutores. Só se leem as colunas precisas, por isso não podem chegar a nenhum
ficheiro nem à API (que só mostra `vehicle_id`). Há um teste que o garante.
*Onde*: `ingestion/raw_telemetry.py` (`PRIVATE_COLUMNS`), `tests/test_ingestion.py`.

**D5 · Fora: IMEIs inválidos e leituras repetidas.**
Um IMEI tem 15 dígitos; o export tinha 191 registos com IMEI `0`. O tracker reenvia o que guardou offline (nos CSVs
diários eram 10,5 % dos registos, alguns 129 vezes); só fica a primeira cópia.
*Onde*: `ingestion/raw_telemetry.py`.

**D6 · O registo de veículos continua (`veh04`, …).**
A tabela imei → `vehicle_id` é atualizada no passo sessions, antes da limpeza, para um veículo novo já ter id quando
o acelerómetro é escalado por veículo.
*Onde*: `sessions/vehicles.py`, `shared/datasets/janelas/veiculos.csv`.

**D7 · Labels das regras: só `road_condition`, `traffic_flow` e `anomaly`.**
São as que a API ainda tem (`<alvo>_label`, `anomaly_label`), só para comparar. As outras da abordagem supervisionada
(`road_group`, `surface_type`, `speed_compliance`) deixaram de ser calculadas.
*Onde*: `sessions/rule_labels.py`.

## Estradas

**D8 · Unidade da estrada: segmentos fixos de 200 m de cada OSM way.**
As janelas começam onde a viagem começa, por isso nunca coincidem entre dias; os segmentos sim. 200 m é o que cobre
uma sequência de 8 pontos do piso (~70-270 m). A posição ao longo da way usa o comprimento real de cada troço, para os
limites dos segmentos não mudarem quando entram dados de outra zona.
*Onde*: `RoadSegmentConfig.length_m`, `sessions/osm.py`.

**D9 · Só estradas com dados suficientes: ≥ 3 sessões, nos dois alvos, no treino e na classificação.**
Com 3 ou mais sessões a mediana vence uma viagem estranha; com 2 decide metade. Experimentou-se ≥ 5 e voltou-se a 3:
com os dados até outubro, ≥ 5 cobria 48 % das sequências do piso, ≥ 3 cobria 63 %. Com o export de 2026-11-23, ≥ 3
cobre 73,1 % (piso) e 67,4 % (tráfego). O resto fica `unknown` até haver mais viagens.
*Onde*: `RoadDataRule.min_sessions`, `roads/coverage.py`.

**D10 · Oversampling por estrada: peso `n_janelas(segmento) ** -0.5`.**
Poucos trajetos repetidos dominam os dados (no piso, o veh01 tinha ~88 % das sequências, quase sempre as mesmas
estradas). Os segmentos menos percorridos são sorteados mais vezes, no treino dos encoders e no K-means do tráfego.
A raiz quadrada fica a meio caminho entre não fazer nada (0) e dar a todos os segmentos o mesmo peso (1). Com mais
dados a distribuição fica mais equilibrada, mas continua melhor assim.
*Onde*: `RoadDataRule.oversampling_power`, `roads/oversampling.py`.

**D11 · 20 % dos segmentos cobertos ficam held-out.**
Nenhum modelo treina neles, nos dois alvos; são as estradas de teste do benchmark. A escolha é um hash do id do
segmento, por isso não muda quando entram dados.
*Onde*: `RoadDataRule.held_out_fraction`, `roads/holdout.py`.

## Estado do piso

**D12 · A classe é da estrada: mediana de todas as sessões do segmento (road profile).**
Nos clusters do 3.º treino, 21 % das passagens discordavam das outras sessões no mesmo segmento, e as que chamavam
`poor` a uma estrada `good` tinham jerk maior em 84 % dos casos (condução, não estrada). Com a mediana, tirar uma sessão
muda a classe de só 5 % dos segmentos. Uma janela sem sequência própria recebe a classe do seu segmento.
*Onde*: `roads/profile.py`, `inference/predict.py`.

**D13 · Road profile de todo o tempo; recency weighting desligado.**
Os dados não têm ainda nenhuma estrada vista antes e depois de uma obra. A opção existe (meia-vida em dias) para
quando os dados cobrirem ~1 ano.
*Onde*: `RoadDataRule.recency_half_life_days` (`None`).

**D14 · O road profile também entra no treino.**
TS2Vec: o mesmo segmento noutra sessão é par positivo (road pairs, perda InfoNCE com peso 0,5). K-means (os dois
modelos): treinado num vetor por segmento (média das sessões), não nas viagens. Os segmentos held-out ficam de fora,
para a consistência medida neles continuar honesta.
*Onde*: `training/road_pairs.py`, `training/ts2vec.py`, `clustering/fit.py` (`segment_profile_vectors`).

## Tráfego

**D15 · A classe é o padrão da estrada, não da viagem.**
O objetivo é encontrar padrões como "às sextas às 17:45 este troço é lento". Mediana das sessões no segmento × tipo de
dia (dia útil / sábado / domingo) × hora; com menos de 3 sessões nesse intervalo, segmento × hora; senão, o segmento
todo o dia; senão `unknown`. Sexta às 17:45 ainda não é possível: em 16 semanas, nenhum segmento × dia × 15 min tinha
≥ 5 sessões, e dia útil × hora cobria 16 % das janelas. Com o export de 2026-11-23, 29 % das janelas com tráfego já usam
segmento × tipo de dia × hora. O nível usado fica registado e fica mais fino sozinho.
*Onde*: `TrafficPatternConfig`, `roads/traffic_pattern.py`.

**D16 · O treino do tráfego continua por janela.**
Pares "mesmo segmento e intervalo" quase não existem com a cobertura atual; o padrão calcula-se na previsão. Rever
quando a cobertura por intervalo passar ~30 %.
*Onde*: `clustering/fit.py` (`fitting_set`).

**D17 · Tabela do tráfego típico à parte.**
`shared/datasets/previsoes/traffic_profile.csv`: uma linha por segmento e intervalo coberto. A API ainda não a lê; a
alteração da API é um passo separado. Os campos novos no ficheiro das previsões (`traffic_flow_pattern_level`,
`traffic_flow_sessions`, `traffic_flow_window_pred`) são ignorados pela API até lá.
*Onde*: `inference/predict.py`, `paths.traffic_profile_csv`.

## Modelos

**D18 · Dois modelos: TS2Vec e GRU autoencoder.**
Duas abordagens diferentes: contrastive learning com convoluções (TS2Vec) e reconstrução com uma rede recorrente
(GRU bidirecional 2 × 128 → vetor de 320 → GRU decoder). Mesmo tamanho de vetor, mesmas sequências, oversampling,
early stopping e K-means, para a comparação ser justa. No tráfego, o GRU vê o mesmo ruído do TS2Vec (OBD apagado, GPS
reamostrado) com a janela limpa como alvo.
*Onde*: `training/ts2vec.py`, `training/gru_autoencoder.py`, `training/encoder_model.py`, `config.MODELS`.

**D19 · Os dois são treinados em todos os `run`.**
O benchmark fica sempre atual. Custa ~30 % mais tempo de GPU.
*Onde*: `training/train.py`.

**D20 · Ganha o melhor no benchmark, por alvo.**
Nos segmentos held-out, o maior ganho de consistência entre sessões face ao acaso (piso: mesma velocidade, tipo de
via e banda de viragem, D27; tráfego: mesmo segmento, tipo de dia e hora, acaso dentro da hora). NMI com o veículo
> 0,15 desqualifica; em empate, TS2Vec. Pode ganhar um modelo diferente em cada alvo. O `predict` usa o vencedor.
No 5.º treino (2026-11-24) o GRU do tráfego tinha o maior ganho (0,73 vs 0,64) mas NMI com o veículo 0,158 e com
"tem OBD" 0,43 (cada cluster tinha ~0 % ou ~100 % de janelas com OBD): desqualificado, ganhou o TS2Vec nos dois alvos.
*Onde*: `BenchmarkConfig`, `evaluation/benchmark.py`, `results/benchmark.csv`, `artifacts/models/selected_models.json`.

## Depois do 5.º treino (2026-11-24)

Os resultados do 5.º treino mostraram três problemas: o `poor` andava com as curvas (velocidade mediana 46 vs 66 km/h,
desvio da viragem 4,0 vs 1,4 °/s, NMI com a viragem 0,11, a maior das variáveis que não deviam contar), o K estava
fixo (10 no tráfego, com silhouette 0,07) e nada dizia se o modelo do tráfego fazia melhor que os próprios limiares
com que as classes são nomeadas (recall das paragens 0,47, nenhum cluster `stop_and_go` nem `road_flow`).

**D26 · O K escolhe-se por folds das estradas de treino, com a pontuação do benchmark.**
Candidatos: piso 2 ou 3 (as classes da API), tráfego 6 a 16. As estradas de treino dividem-se em 2 folds por hash do
segmento; o K-means de cada K é treinado num fold e medido no outro (ganho de consistência, NMI com o veículo,
recall das paragens). Ganha o maior ganho com NMI ≤ 0,15; em empate, o menor K. Não pela silhouette (0,03-0,15 para
quase todos os K; no tráfego sobe só em K = 2) nem nos segmentos held-out (o benchmark tem de medir o K escolhido
sem ter ajudado a escolhê-lo). O limiar do `stop_and_go` (≥ 50 % das janelas com paragens) fica: o cluster 0 do 5.º
treino tinha 44 %, mas baixar o limiar para caber nele seria ajustar as regras a um treino.
*Onde*: `ClusteringConfig.k_candidates`, `clustering/fit.py` (`select_k`, `score_k`, `choose_k`),
`roads/holdout.py` (`segment_folds`), `results/k_selection.csv`.

**D27 · O acaso do piso também mantém a banda de viragem.**
Quintis do desvio da taxa de viragem de cada janela. Se a classe seguisse só as curvas, uma estrada com curvas teria
sempre a mesma classe e isso contava como consistência; baralhar dentro da banda tira esse ganho de graça. O ganho
antigo (sem viragem) continua em `evaluation_road_condition.csv`, para comparar com os treinos anteriores.
*Onde*: `evaluation/metrics.py` (`turn_band`, `with_road_condition_strata`), `evaluation/benchmark.py`.

**D28 · A regressão das manobras também usa o ponto anterior e o seguinte.**
O GPS dá a velocidade e o rumo como diferenças entre dois registos, ou seja, do passo que acaba no ponto (meio passo
atrás do acelerómetro), e a caixa abana à entrada e à saída das curvas. Só com o valor do próprio ponto, esses
solavancos ficavam no resíduo como "vibração". Com os vizinhos, a regressão tem 6 sinais + constante por sessão
(≥ 30 pontos). `manoeuvre_neighbour_points = 0` volta à versão anterior. Muda o que o encoder vê: treinar de novo a
partir do `clean`.
*Onde*: `RoadConditionCleaning.manoeuvre_neighbour_points`, `cleaning/accelerometer.py` (`manoeuvres_with_neighbours`).

**D29 · Opção, desligada: deixar de fora as janelas que viram demasiado.**
`max_turn_rate_std_dps` tira essas janelas das sequências do piso (a janela continua a receber a classe do seu
segmento pelo road profile). Fica desligada até o passo explain mostrar que, depois de D28, o `poor` ainda segue as
curvas: custa cobertura em rotundas e cruzamentos.
*Onde*: `RoadConditionCleaning.max_turn_rate_std_dps`, `cleaning/road_condition.py` (`_without_sharp_turns`).

**D30 · O benchmark tem uma linha `rules` por alvo.**
Medida como os modelos, nos mesmos segmentos held-out, mas sem modelo: as labels antigas das regras (piso) e os
limiares dos nomes dos clusters aplicados a cada janela (tráfego). Nunca ganha. Um vencedor que não a bate
(`beats_rules = False`) dá um aviso: as classes do tráfego são definidas por esses limiares, por isso um encoder que
não os bate não acrescenta nada.
*Onde*: `evaluation/benchmark.py` (`rules_score`), `clustering/naming.py` (`name_traffic_windows`).

**D31 · Passo `explain`: o que os clusters seguem.**
Três verificações, no fim do `run` (se falhar, o ficheiro da API já está escrito): channel ablation (que canais o
encoder usa), modelo substituto com papéis signal / confound / context e uma árvore de profundidade 3 (que features
legíveis explicam os clusters), e bandas de viragem (o `poor` continua a vibrar mais e a ser consistente entre
janelas que viram o mesmo?). O jerk conta como signal: é calculado dos mesmos eixos que o encoder do piso vê.
*Onde*: `ExplainConfig`, `evaluation/explain.py`, `results/explain_*`.

**D32 · O treino fica como está: AdamW, cosine annealing, early stopping.**
Verificado no 5.º treino: as quatro curvas descem e estabilizam sem picos nem NaN, o early stopping parou três dos
quatro modelos (o GRU do piso chegou às 300 epochs já plano, com o learning rate no mínimo do cosine). A validação
ficava abaixo do treino porque não tinha o ruído do treino; desde D33 só o TS2Vec do piso fica abaixo, por causa da
perda dos road pairs, que só o treino tem.
Os problemas encontrados estão no que a representação apanha (curvas, OBD), não em quão bem é otimizada, por isso
outro otimizador, warmup ou mixed precision não os resolvem. Gradient clipping só se aparecer um pico ou NaN.
*Onde*: `training/encoder_model.py` (`EncoderModel.fit`), `results/figures/training_curves.png`.

**D33 · A perda de validação mede a mesma tarefa que o treino, com o mesmo ruído.**
Antes, a validação corria em modo de avaliação: sem máscaras aleatórias, sem dropout, sem augmentation nem dropout de
canais. Para o TS2Vec isso é só fazer coincidir dois recortes da mesma janela limpa, o que fica fácil depressa: no
5.º treino, a validação do piso caiu para ~0,02 à epoch 50 (treino ~4,4) e ficou plana, por isso o early stopping
olhava para uma linha que já não mexia. Agora a validação usa o mesmo ruído, sorteado com a mesma seed em todas as
epochs (as perdas só mudam porque os pesos mudaram). Os road pairs ficam de fora: apontam para posições do treino.
A seed da validação deixou também de mexer no gerador da GPU do treino (antes, depois de cada validação, as máscaras
do treino na GPU recomeçavam do mesmo estado). Muda a epoch escolhida: treinar de novo a partir do `train`.
*Onde*: `training/encoder_model.py` (`validation_loss`, `_epoch`), `training/ts2vec.py`, `training/gru_autoencoder.py`,
`tests/test_models_and_benchmark.py`.

## Meteorologia

**D21 · Fora dos modelos e do produto, por agora.**
Fonte possível: API histórica do Open-Meteo (grátis, sem key, horária). Até outubro, 5 % das sessões foram à chuva e a
chuva não mudou as classes (`poor` 37,2 % à chuva vs 38,8 % a seco no mesmo segmento; tráfego igual). Se um dia for
para mostrar, é trabalho da API. Voltar a verificar com dados de inverno: `python pipeline.py weather`.
*Onde*: `evaluation/weather.py`.

## Código e documentação

**D22 · Código em inglês, documentação em português.**
Código, comentários e mensagens da linha de comandos em inglês. A API fica como está (as suas colunas em português,
`janela_key`, `inicio`, …, e as classes que aceita). READMEs e documentação em português, com os termos técnicos em
inglês (road profile, oversampling, embedding, K-means, …).

**D23 · Sem notebooks; uma pasta por passo.**
`ingestion/`, `sessions/`, `cleaning/`, `roads/`, `training/`, `clustering/`, `evaluation/`, `inference/`, um comando
(`pipeline.py`) e testes (`tests/`). O que faz cada ficheiro: [code_guide.md](code_guide.md).

**D24 · `supervised_training/` fica congelada.**
Fica como referência. Os seus notebooks liam os CSVs diários apagados, por isso já não correm.

**D25 · Um commit em `main`, sem push.**
O push fica para depois de correr no servidor.
