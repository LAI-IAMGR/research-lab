"""Dá a cada janela um cluster de piso e de tráfego, com os modelos do treino não supervisionado.

Uso (no environment iamgr, dentro de unsupervised_training/), depois do treino (run_pipeline.py --treino):
    python run_pipeline.py --prever                                      # dados novos -> sequências (normalização do treino)
    python ../supervised_training/prever.py --modelos models_producao    # base: todas as janelas, road_group, surface_type
    python prever.py                                                     # piso e tráfego por clusters
    python prever.py --base outra_base.csv --saida outra_saida.csv

Não treina nada. Usa de models/ o encoder TS2Vec (ts2vec_<alvo>.pt, do 04_representacao), o K-means com os nomes
dos clusters (kmeans_<alvo>.joblib) e as estatísticas do 03_limpeza com que o encoder foi treinado
(normalizacao.json), estes dois guardados pelo 05_clusters. As sequências vêm do 03_limpeza em modo prever
(datasets/prever/), normalizadas com essas estatísticas e nunca com estatísticas recalculadas nos dados novos.

A base é o previsoes.csv do supervisionado: todas as janelas do janelas_dataset.csv, com os dados, as labels, o
trajeto e as previsões de road_group e surface_type, que esta abordagem não tem. A saída é essa tabela, com:
    road_condition_pred, _conf, _modelo    substituídos pelo cluster do piso (bom / mau -> good / poor; com K = 3 também
                                           razoável -> fair); "unknown" com conf 0 nas janelas sem sequência de piso
                                           (menos de PISO_N_PONTOS pontos acima de 20 km/h com amostragem regular, no
                                           03_limpeza: inclui quase todas as do veh02, que regista a cada 2-8 s)
    traffic_flow_pred, _conf, _modelo      novos: o cluster da janela de tráfego (60 s) da mesma sessão que mais se
                                           sobrepõe no tempo; vazios quando nenhuma se sobrepõe
    road_condition_cluster, traffic_flow_cluster    o número do cluster no K-means (para análise)
    model_version, processed_utc           a versão do supervisionado + a destes modelos, e a hora desta execução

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
BASE = RAIZ / "../shared/datasets/previsoes/previsoes.csv"
SAIDA = RAIZ / "../shared/datasets/previsoes/previsoes_nao_supervisionado.csv"

## NOMES DO PISO NO 05_clusters -> CLASSES DA API (RoadCondition)
PISO_API = {"bom": "good", "razoável": "fair", "mau": "poor"}
SEM_PISO = "unknown"
CONF_MIN = 0.5          # o front end mostra "unknown" abaixo disto (R5, CONF_MIN da API); aqui só para o resumo
MODELO = "TS2Vec + K-means (K = {k})"


def sha256(caminho):
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def epoca_s(datas):
    return (datas - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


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
    parser.add_argument("--base", default=str(BASE), help="previsoes.csv do supervisionado (todas as janelas)")
    parser.add_argument("--saida", default=str(SAIDA), help="ficheiro CSV com as previsões")
    args = parser.parse_args()
    caminho_base, saida = Path(args.base), Path(args.saida)

    norm_path = MODELS_DIR / "normalizacao.json"
    if not norm_path.exists():
        raise SystemExit(f"{norm_path} não existe: python run_pipeline.py --desde clusters (guarda-o com o K-means)")
    with norm_path.open(encoding="utf-8") as f:
        janela_trafego_s = json.load(f)["trafego"]["janela_s"]

    ## BASE: TUDO COMO TEXTO, PARA AS COLUNAS QUE NÃO MUDAM SAÍREM IGUAIS AO QUE O SUPERVISIONADO ESCREVEU
    if not caminho_base.exists():
        raise SystemExit(f"{caminho_base} não existe: corre primeiro o prever.py do supervised_training")
    base = pd.read_csv(caminho_base, dtype=str, keep_default_na=False)
    atuais = set(pd.read_csv(JANELAS_DATASET, usecols=["janela_key"])["janela_key"])
    if set(base["janela_key"]) != atuais:
        raise SystemExit(f"{caminho_base} não tem as janelas do janelas_dataset.csv atual: corre primeiro o "
                         "prever.py do supervised_training")

    piso, k_piso = clusters("piso")
    traf, k_traf = clusters("trafego")
    if not set(piso["janela_key"]) <= atuais:
        raise SystemExit("as sequências do piso não são das janelas atuais: python run_pipeline.py --desde sessoes --prever")

    out = base.copy()
    chave = out["janela_key"]

    p = piso.set_index("janela_key")
    tem_piso = chave.isin(p.index)
    out["road_condition_pred"] = chave.map(p["pred"].map(lambda n: PISO_API.get(n, n))).fillna(SEM_PISO)
    out["road_condition_conf"] = chave.map(p["conf"]).fillna(0.0)
    out["road_condition_modelo"] = MODELO.format(k=k_piso)
    out["road_condition_cluster"] = chave.map(p["cluster"]).astype("Int64")

    t = trafego_por_janela(base, traf, janela_trafego_s)
    tem_traf = chave.isin(t.index)
    out["traffic_flow_pred"] = chave.map(t["pred"]).fillna("")
    out["traffic_flow_conf"] = chave.map(t["conf"])
    out["traffic_flow_modelo"] = np.where(tem_traf, MODELO.format(k=k_traf), "")
    out["traffic_flow_cluster"] = chave.map(t["cluster"]).astype("Int64")

    ## AS COLUNAS NOVAS AO PÉ DO road_condition; O TRAJETO (GRANDE) CONTINUA NO FIM
    novas = ["road_condition_cluster", "traffic_flow_pred", "traffic_flow_conf", "traffic_flow_modelo",
             "traffic_flow_cluster"]
    resto = [c for c in out.columns if c not in novas]
    i = resto.index("road_condition_modelo") + 1
    out = out[resto[:i] + novas + resto[i:]]

    versao = datetime.fromtimestamp(max(f.stat().st_mtime for f in MODELS_DIR.glob("*") if f.is_file()), UTC)
    out["model_version"] = out["model_version"] + "+ns-" + versao.strftime("%Y%m%d-%H%M")
    out["processed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")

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
