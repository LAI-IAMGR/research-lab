"""Dá a cada janela um cluster de piso e de tráfego, com os modelos do treino não supervisionado.

Uso (no environment iamgr, dentro de unsupervised_training/), depois do treino (run_pipeline.py --treino):
    python run_pipeline.py --prever          # dados novos -> janelas e sequências (normalização do treino)
    python prever.py                         # piso e tráfego por clusters
    python prever.py --saida outra_saida.csv

Não treina nada e não depende do supervised_training: a saída só tem previsões dos dois alvos desta abordagem
(road_condition e traffic_flow). Usa de models/ o encoder TS2Vec (ts2vec_<alvo>.pt, do 04_representacao), o K-means
com os nomes dos clusters (kmeans_<alvo>.joblib) e as estatísticas do 03_limpeza com que o encoder foi treinado
(normalizacao.json), estes dois guardados pelo 05_clusters. As sequências vêm do 03_limpeza em modo prever
(datasets/prever/), normalizadas com essas estatísticas e nunca com estatísticas recalculadas nos dados novos.

As janelas vêm dos ficheiros partilhados que o 02_sessoes escreve (janelas_dataset.csv e trajetos.csv). A saída tem
todas as janelas (para substituir a tabela inteira na base de dados), uma por linha, com:
    os dados da janela (medições, medianas dos sensores, colunas osm_*), sem o IMEI (R8), como o 02_sessoes os escreveu
    vehicle_id                             veh01, veh02, ... (a mesma tabela imei -> id do supervisionado,
                                           ../shared/datasets/janelas/veiculos.csv)
    road_condition_label, traffic_flow_label, anomaly_label    as labels das regras do 02_sessoes (só para comparar;
                                           as dos outros alvos do supervisionado não entram)
    road_condition_pred, _conf, _modelo    a classe do cluster do piso (PISO_API: bom / mau -> good / poor; com K = 3
                                           também razoável -> fair); "unknown" com conf 0 nas janelas sem sequência de
                                           piso (menos de PISO_N_PONTOS pontos acima de 20 km/h com amostragem regular,
                                           no 03_limpeza: inclui quase todas as do veh02, que regista a cada 2-8 s)
    traffic_flow_pred, _conf, _modelo      a classe do cluster (TRAFEGO_API: parado -> stopped, lento / congestionado
                                           -> slow, urbano fluido -> urban_flow, via rápida livre -> highway_flow, ...)
                                           da janela de tráfego (60 s) da mesma sessão que mais se sobrepõe no tempo;
                                           "unknown" com conf 0 quando nenhuma se sobrepõe
    road_condition_cluster, traffic_flow_cluster    o número do cluster no K-means (para análise)
    model_version, processed_utc           a versão destes modelos e a hora desta execução (R7)
    trajeto                                os pontos GPS da janela, JSON [[lat, lon], ...] (de trajetos.csv)

conf: o K-means não dá probabilidades. Usa-se a pertença calibrada do confianca.py: exp(-d² / T) a cada centróide,
somada nos clusters com o mesmo nome (`urbano fluido` e `urbano fluido 2` são a mesma classe), com a temperatura T
calibrada no 05_clusters (guardada no kmeans_<alvo>.joblib). conf = 0.7 quer dizer que, nas sessões de validação, as
janelas com essa confiança ficaram na mesma classe em ~70 % das perturbações a que o encoder é indiferente.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from confianca import pertenca
from ts2vec import TS2Vec

RAIZ = Path(__file__).resolve().parent
MODELS_DIR = RAIZ / "models"
PREVER_DIR = RAIZ / "datasets" / "prever"
JANELAS_DATASET = RAIZ / "../shared/datasets/janelas/janelas_dataset.csv"
TRAJETOS = RAIZ / "../shared/datasets/janelas/trajetos.csv"
VEICULOS = RAIZ / "../shared/datasets/janelas/veiculos.csv"
SAIDA = RAIZ / "../shared/datasets/previsoes/previsoes_nao_supervisionado.csv"

## SÓ OS DOIS ALVOS DESTA ABORDAGEM: AS LABELS DAS REGRAS DELES (E A anomaly) FICAM COMO <alvo>_label, PARA COMPARAR;
## AS DOS OUTROS ALVOS DO SUPERVISIONADO SAEM
LABELS = ["road_condition", "traffic_flow", "anomaly"]
OUTROS_ALVOS = ["road_group", "surface_type", "speed_compliance"]

## NOMES DOS CLUSTERS NO 05_clusters (NOMES_PISO, NOMES_TRAFEGO, SEM O NÚMERO) -> CLASSES DA API (RoadCondition,
## TrafficFlow em api/app/schemas/janela.py). UM NOME NOVO TEM DE SER ACRESCENTADO AQUI E NA API
PISO_API = {"bom": "good", "razoável": "fair", "mau": "poor"}
TRAFEGO_API = {"parado": "stopped", "pára-arranca": "stop_and_go", "lento / congestionado": "slow",
               "urbano fluido": "urban_flow", "estrada fluida": "road_flow", "via rápida livre": "highway_flow"}
SEM_CLASSE = "unknown"  # janela sem sequência de piso / sem janela de tráfego que se sobreponha
CONF_MIN = 0.5          # o front end mostra "unknown" abaixo disto (R5, CONF_MIN da API); aqui só para o resumo
MODELO = "TS2Vec + K-means (K = {k})"


def sha256(caminho):
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def epoca_s(datas):
    return (datas - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def classes_api(pred, mapa, alvo):
    """Nome do cluster -> classe da API; para se um nome não tiver classe (a API não o aceitaria)."""
    sem = sorted(set(pred) - set(mapa))
    if sem:
        raise SystemExit(f"{alvo}: os clusters {sem} não têm classe da API: acrescenta-os ao "
                         f"{'PISO_API' if alvo == 'piso' else 'TRAFEGO_API'} (e à API, api/app/schemas/janela.py)")
    return pred.map(mapa)


def clusters(alvo):
    """Cluster, classe, nome e pertença de cada sequência de datasets/prever/<alvo>. Devolve (meta, K)."""
    enc_path, km_path = MODELS_DIR / f"ts2vec_{alvo}.pt", MODELS_DIR / f"kmeans_{alvo}.joblib"
    for p in (enc_path, km_path):
        if not p.exists():
            raise SystemExit(f"{p} não existe: treina (python run_pipeline.py --desde representacao); se o encoder "
                             "já existe, basta guardar o K-means (python run_pipeline.py --desde clusters)")
    km = joblib.load(km_path)
    if km["encoder_sha256"] != sha256(enc_path):
        raise SystemExit(f"{km_path.name} não é do {enc_path.name} atual: python run_pipeline.py --desde clusters")
    if "temperatura" not in km:
        raise SystemExit(f"{km_path.name} não tem a confiança calibrada: python run_pipeline.py --desde clusters")
    encoder, info = TS2Vec.load(enc_path)

    caminho = PREVER_DIR / f"{alvo}.npz"
    if not caminho.exists():
        raise SystemExit(f"{caminho} não existe: python run_pipeline.py --prever (ou --desde sessoes --prever)")
    z = np.load(caminho)
    meta = pd.read_parquet(PREVER_DIR / f"{alvo}_meta.parquet")
    if list(z["canais"]) != list(info["canais"]):
        raise SystemExit(f"{alvo}: os canais das sequências não são os do encoder; python run_pipeline.py --prever")

    ## COMO NO 05_clusters: VETORES COM NORMA 1
    emb = encoder.encode(z["X"], z["mask"])
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    d2 = km["kmeans"].transform(emb) ** 2

    nomes = pd.Series(km["nomes"]).sort_index()            # cluster -> nome, pela ordem dos centróides
    assert list(nomes.index) == list(range(d2.shape[1])), f"{km_path.name}: nomes e centróides não batem certo"
    pred, conf = pertenca(d2, km["temperatura"], nomes.to_numpy())
    cluster = d2.argmin(1)
    return meta.assign(cluster=cluster, classe=nomes.to_numpy()[cluster], pred=pred, conf=conf.round(4)), len(nomes)


def ids_veiculos(jan):
    """imei -> veh01, veh02, ... (R8). A tabela é a mesma do supervisionado, para cada carro ter o mesmo id nas duas
    abordagens e nas execuções seguintes; um IMEI novo ganha o id seguinte, pela mesma ordem (o seu primeiro início)."""
    mapa = (pd.read_csv(VEICULOS, dtype=str) if VEICULOS.exists()
            else pd.DataFrame(columns=["imei", "vehicle_id"]))
    conhecidos = set(mapa["imei"])
    novos = [i for i in jan.sort_values("inicio")["imei"].unique() if i not in conhecidos]
    if novos:
        ids = [f"veh{len(mapa) + k + 1:02d}" for k in range(len(novos))]
        mapa = pd.concat([mapa, pd.DataFrame({"imei": novos, "vehicle_id": ids})], ignore_index=True)
        mapa.to_csv(VEICULOS, index=False)
    return jan["imei"].map(dict(zip(mapa["imei"], mapa["vehicle_id"])))


def trafego_por_janela(base, traf, janela_s):
    """Para cada janela da API, a janela de tráfego da mesma sessão que mais se sobrepõe no tempo (opção (a))."""
    jan = pd.DataFrame({"janela_key": base["janela_key"],
                        "session_id": pd.to_numeric(base["session_id"]).astype("int64"),
                        ## ALGUMAS DATAS TÊM MILISSEGUNDOS E OUTRAS NÃO
                        "ini": epoca_s(pd.to_datetime(base["inicio"], utc=True, format="ISO8601")),
                        "fim": epoca_s(pd.to_datetime(base["fim"], utc=True, format="ISO8601"))})
    t = pd.DataFrame({"session_id": traf["session_id"].astype("int64"), "ini_t": epoca_s(traf["inicio"]),
                      "cluster": traf["cluster"], "pred": traf["pred"], "conf": traf["conf"]})
    t["fim_t"] = t["ini_t"] + janela_s
    par = jan.merge(t, on="session_id")
    par["sobrepoe_s"] = np.minimum(par["fim"], par["fim_t"]) - np.maximum(par["ini"], par["ini_t"])
    ## >= 0: UMA JANELA DE UM SÓ PONTO (DURAÇÃO 0) CONTA SE ESTIVER DENTRO DA JANELA DE TRÁFEGO
    par = par[par["sobrepoe_s"] >= 0].sort_values(["janela_key", "sobrepoe_s"], ascending=[True, False])
    return par.drop_duplicates("janela_key").set_index("janela_key")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saida", default=str(SAIDA), help="ficheiro CSV com as previsões")
    args = parser.parse_args()
    saida = Path(args.saida)

    norm_path = MODELS_DIR / "normalizacao.json"
    if not norm_path.exists():
        raise SystemExit(f"{norm_path} não existe: python run_pipeline.py --desde clusters (guarda-o com o K-means)")
    with norm_path.open(encoding="utf-8") as f:
        janela_trafego_s = json.load(f)["trafego"]["janela_s"]
    for p in (JANELAS_DATASET, TRAJETOS):
        if not p.exists():
            raise SystemExit(f"{p} não existe: python run_pipeline.py --prever (o 02_sessoes escreve-o)")

    ## JANELAS: TUDO COMO TEXTO, PARA OS DADOS SAÍREM IGUAIS AO QUE O 02_sessoes ESCREVEU
    jan = pd.read_csv(JANELAS_DATASET, dtype=str, keep_default_na=False)
    atuais = set(jan["janela_key"])

    piso, k_piso = clusters("piso")
    traf, k_traf = clusters("trafego")
    if not set(piso["janela_key"]) <= atuais:
        raise SystemExit("as sequências do piso não são das janelas atuais: python run_pipeline.py --desde sessoes --prever")

    out = (jan.drop(columns=["janela_id", "imei", *OUTROS_ALVOS])
           .rename(columns={t: f"{t}_label" for t in LABELS}))
    out.insert(out.columns.get_loc("session_id") + 1, "vehicle_id", ids_veiculos(jan))
    chave = out["janela_key"]

    p = piso.set_index("janela_key")
    tem_piso = chave.isin(p.index)
    out["road_condition_pred"] = chave.map(classes_api(p["pred"], PISO_API, "piso")).fillna(SEM_CLASSE)
    out["road_condition_conf"] = chave.map(p["conf"]).fillna(0.0)
    out["road_condition_modelo"] = MODELO.format(k=k_piso)
    out["road_condition_cluster"] = chave.map(p["cluster"]).astype("Int64")

    t = trafego_por_janela(jan, traf, janela_trafego_s)
    tem_traf = chave.isin(t.index)
    out["traffic_flow_pred"] = chave.map(classes_api(t["pred"], TRAFEGO_API, "trafego")).fillna(SEM_CLASSE)
    out["traffic_flow_conf"] = chave.map(t["conf"]).fillna(0.0)
    out["traffic_flow_modelo"] = MODELO.format(k=k_traf)
    out["traffic_flow_cluster"] = chave.map(t["cluster"]).astype("Int64")

    versao = datetime.fromtimestamp(max(f.stat().st_mtime for f in MODELS_DIR.glob("*") if f.is_file()), UTC)
    out["model_version"] = "ns-" + versao.strftime("%Y%m%d-%H%M")
    out["processed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")

    ## O TRAJETO (GRANDE) NO FIM; VEM DO 02_sessoes DA MESMA EXECUÇÃO, POR ISSO TEM DE HAVER UM POR JANELA
    out["trajeto"] = chave.map(pd.read_csv(TRAJETOS, index_col="janela_key")["trajeto"])
    if out["trajeto"].isna().any():
        raise SystemExit(f"{out['trajeto'].isna().sum()} janelas sem trajeto: {TRAJETOS} não é da mesma execução "
                         "do 02_sessoes (python run_pipeline.py --desde sessoes --prever)")

    ## RESUMO (R6): ONDE HÁ LABEL DAS REGRAS, QUANTAS VEZES O CLUSTER CONCORDA (SÓ REFERÊNCIA: AS REGRAS NÃO SÃO VERDADE)
    lab = out["road_condition_label"]
    com_label = tem_piso & lab.ne("")
    print(f"piso:    {tem_piso.mean():.1%} das {len(out):,} janelas com cluster | "
          f"conf >= {CONF_MIN}: {(out.loc[tem_piso, 'road_condition_conf'] >= CONF_MIN).mean():.1%} | "
          f"concorda com a label das regras em {(out.loc[com_label, 'road_condition_pred'] == lab[com_label]).mean():.1%} "
          f"das {com_label.sum():,} com label")
    print(f"         {out['road_condition_pred'].value_counts().to_dict()}")
    print(f"tráfego: {tem_traf.mean():.1%} das janelas com cluster | "
          f"conf >= {CONF_MIN}: {(out.loc[tem_traf, 'traffic_flow_conf'] >= CONF_MIN).mean():.1%}")
    print(f"         {out.loc[tem_traf, 'traffic_flow_pred'].value_counts().to_dict()}")

    ## FICHEIRO TEMPORÁRIO PRIMEIRO, PARA UMA EXECUÇÃO INTERROMPIDA NUNCA DEIXAR UM CSV A MEIO
    saida.parent.mkdir(parents=True, exist_ok=True)
    tmp = saida.with_name(saida.name + ".part")
    out.to_csv(tmp, index=False)
    tmp.replace(saida)
    print(f"\n{len(out):,} janelas -> {saida} (model_version {out['model_version'].iat[0]})")


if __name__ == "__main__":
    main()
