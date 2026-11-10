"""Dá targets a todas as janelas: aplica os modelos escolhidos ao janelas_dataset.csv.

Uso (no environment iamgr, na raiz do repositório):
    python run_pipeline.py && python prever.py   # dados novos -> janelas -> previsões (o que o cron corre)
    python prever.py --saida outro.csv
    python prever.py --modelos models_otimizados   # usa os modelos do procurar_hiperparametros.py

Não treina nada. Usa os modelos de models/ e o pré-processamento que o 04_treino.ipynb lá deixa
(o do 03_limpeza.ipynb do mesmo treino): as janelas são transformadas com o imputer, o scaler e o
PCA ajustados no treino, nunca reajustados nos dados novos.

Cada linha da saída é uma janela, com:
    os dados não processados da janela (medições, medianas dos sensores, colunas osm_*), sem o IMEI (R8)
    vehicle_id                       veh01, veh02, ... (a tabela imei -> id fica em ../shared/datasets/janelas/veiculos.csv)
    <alvo>_label                     a label das regras / OSM (ou a manual), vazia quando nenhuma decidiu
    <alvo>_pred, <alvo>_conf         para cada alvo de MODELOS: a previsão e a confiança 0-1 (R5: abaixo
                                     de 0.6 o front end mostra "unknown"; aqui fica a previsão em bruto)
    <alvo>_modelo                    dataset e modelo que deram a previsão
    model_version, processed_utc     de onde e quando veio a linha (R7)
    trajeto                          os pontos GPS da janela, JSON [[lat, lon], ...] (de ../shared/datasets/janelas/trajetos.csv)

A saída tem sempre todas as janelas, para substituir a tabela inteira na base de dados.
"""

import argparse
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import torch

from avaliar_modelos import (
    BATCH_SIZE,
    MODELS_DIR,
    RAIZ,
    carregar,
    construir_modelo,
    construir_sequencias,
    nome_ficheiro,
)

JANELAS_DATASET = RAIZ / "../shared/datasets/janelas/janelas_dataset.csv"
SAIDA = RAIZ / "../shared/datasets/previsoes/previsoes.csv"
VEICULOS = RAIZ / "../shared/datasets/janelas/veiculos.csv"
TRAJETOS = RAIZ / "../shared/datasets/janelas/trajetos.csv"
GROUP_COL = "session_id"

## MODELO DE CADA ALVO: (DATASET, MODELO), COM OS NOMES DO 04_treino.ipynb. UM ALVO QUE NÃO ESTÁ AQUI FICA SÓ COM A LABEL.
## speed_compliance E traffic_flow SÃO REGRAS (R4), POR ISSO NÃO TÊM MODELO
MODELOS = {
    "road_group": ("Sem PCA", "CNN-LSTM"),
    "surface_type": ("Sem PCA", "LSTM"),
    "road_condition": ("Sem PCA", "CNN-LSTM"),
}
LABELS = [
    "road_group",
    "surface_type",
    "road_condition",
    "speed_compliance",
    "traffic_flow",
    "anomaly",
]


def preprocessar(jan, prep):
    """As transformações do 03_limpeza.ipynb, com o que lá foi ajustado. Devolve {dataset: features}."""
    df = jan.copy()
    for flag, col in prep["flags"].items():
        df[flag] = (
            df[col].isnull() if col in df.columns else pd.Series(True, index=df.index)
        ).astype(int)
    f = df.drop(columns=[c for c in prep["nao_features"] if c in df.columns])
    f = pd.get_dummies(
        f, columns=[c for c in prep["str_columns"] if c in f.columns], dtype=int
    )
    for c in prep["bool_columns"]:
        if c in f.columns:
            f[c] = f[c].astype(int)

    ## AS COLUNAS DO TREINO, PELA MESMA ORDEM; UMA CATEGORIA QUE NÃO APARECE NOS DADOS NOVOS É 0, NÃO NULO
    dummies = [
        c
        for c in prep["colunas"]
        if any(c.startswith(s + "_") for s in prep["str_columns"])
    ]
    f = f.reindex(columns=prep["colunas"]).apply(pd.to_numeric, errors="coerce")
    f[dummies] = f[dummies].fillna(0)
    f = f.replace([np.inf, -np.inf], np.nan)

    X = prep["scaler"].transform(prep["imputer"].transform(f))
    return {
        "Sem PCA": pd.DataFrame(X, columns=prep["features_sem_pca"], index=jan.index),
        "PCA": pd.DataFrame(
            prep["pca"].transform(X), columns=prep["colunas_pc"], index=jan.index
        ),
    }


def probabilidades(guardado, feats, grupos, cache_seqs):
    """(n_janelas, n_classes) com a probabilidade de cada classe."""
    X = feats[guardado["features"]].to_numpy(np.float32)
    if guardado["tipo"] == "sklearn":
        return guardado["modelo"].predict_proba(X)
    seq_len = guardado["seq_len"]
    chave = (guardado["dataset"], seq_len, tuple(guardado["features"]))
    if chave not in cache_seqs:
        cache_seqs[chave] = construir_sequencias(X, grupos, seq_len)
    seqs = cache_seqs[chave]
    modelo = construir_modelo(guardado)
    with torch.no_grad():
        return torch.cat(
            [
                modelo(torch.from_numpy(seqs[i : i + BATCH_SIZE])).softmax(1)
                for i in range(0, len(seqs), BATCH_SIZE)
            ]
        ).numpy()


def ids_veiculos(jan):
    """imei -> veh01, veh02, ... (R8). A tabela fica em VEICULOS para cada carro manter o id nas execuções seguintes."""
    mapa = (
        pd.read_csv(VEICULOS, dtype=str)
        if VEICULOS.exists()
        else pd.DataFrame(columns=["imei", "vehicle_id"])
    )
    conhecidos = set(mapa["imei"])
    novos = [
        i
        for i in jan.sort_values("inicio")["imei"].astype(str).unique()
        if i not in conhecidos
    ]
    if novos:
        ids = [f"veh{len(mapa) + k + 1:02d}" for k in range(len(novos))]
        mapa = pd.concat(
            [mapa, pd.DataFrame({"imei": novos, "vehicle_id": ids})], ignore_index=True
        )
        mapa.to_csv(VEICULOS, index=False)
    return jan["imei"].astype(str).map(dict(zip(mapa["imei"], mapa["vehicle_id"])))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--saida", default=str(SAIDA), help="ficheiro CSV com as previsões"
    )
    parser.add_argument(
        "--modelos",
        default=str(MODELS_DIR),
        help="pasta dos modelos (e do preprocessamento.joblib)",
    )
    args = parser.parse_args()
    pasta_modelos = RAIZ / args.modelos
    caminho_prep = pasta_modelos / "preprocessamento.joblib"

    if not caminho_prep.exists():
        raise SystemExit(
            f"{caminho_prep} não existe: treina primeiro (python run_pipeline.py --desde limpeza --treino)"
        )
    prep = joblib.load(caminho_prep)
    jan = pd.read_csv(JANELAS_DATASET, low_memory=False)
    grupos = jan[GROUP_COL].to_numpy()
    assert (np.diff(grupos) >= 0).all(), (
        "as janelas têm de estar por sessão (os modelos de sequência usam as vizinhas)"
    )
    feats = preprocessar(jan, prep)

    out = (
        jan.drop(columns=["janela_id", "imei"])
        .rename(columns={t: f"{t}_label" for t in LABELS})
        .copy()
    )
    out.insert(out.columns.get_loc("session_id") + 1, "vehicle_id", ids_veiculos(jan))

    novas, cache_seqs, datas = {}, {}, [caminho_prep.stat().st_mtime]
    for alvo, (nome_ds, nome) in MODELOS.items():
        base = pasta_modelos / nome_ficheiro(nome_ds, alvo, nome)
        caminho = next(
            (
                p
                for p in (base.with_suffix(".joblib"), base.with_suffix(".pt"))
                if p.exists()
            ),
            None,
        )
        if caminho is None:
            raise SystemExit(f"{alvo}: não há modelo {base}.joblib / .pt")
        guardado = carregar(caminho)
        ## COM PCA O MODELO PODE USAR SÓ AS PRIMEIRAS k COMPONENTES (procurar_hiperparametros.py)
        if not set(guardado["features"]) <= set(feats[nome_ds].columns):
            raise SystemExit(
                f"{caminho.name}: as features do modelo não são as do pré-processamento atual; "
                "treina outra vez (python run_pipeline.py --desde limpeza --treino)"
            )

        proba = probabilidades(guardado, feats[nome_ds], grupos, cache_seqs)
        pred = pd.Series(
            np.asarray(guardado["classes"])[proba.argmax(1)], index=out.index
        )
        novas[f"{alvo}_pred"] = pred
        novas[f"{alvo}_conf"] = proba.max(1).round(4)
        novas[f"{alvo}_modelo"] = f"{nome_ds} | {nome}"
        datas.append(caminho.stat().st_mtime)

        ## VERIFICAÇÃO RÁPIDA (R6): ONDE HÁ LABEL, QUANTAS VEZES A PREVISÃO CONCORDA COM ELA
        label = out[f"{alvo}_label"]
        tem = label.notna()
        print(
            f"{alvo:15} {nome_ds} | {nome:12} | concorda com a label em {(pred[tem] == label[tem]).mean():.1%} "
            f"das {tem.sum():,} janelas com label | previsões: {pred.value_counts().to_dict()}"
        )

    novas["model_version"] = datetime.fromtimestamp(max(datas), UTC).strftime(
        "%Y%m%d-%H%M"
    )
    novas["processed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    out = pd.concat([out, pd.DataFrame(novas, index=out.index)], axis=1)

    ## O TRAJETO VEM DO 02_sessoes.ipynb DA MESMA EXECUÇÃO; UMA JANELA SEM TRAJETO QUER DIZER QUE OS FICHEIROS NÃO BATEM CERTO
    if not TRAJETOS.exists():
        raise SystemExit(
            f"{TRAJETOS} não existe: corre o 02_sessoes.ipynb (python run_pipeline.py --desde sessoes)"
        )
    out["trajeto"] = out["janela_key"].map(
        pd.read_csv(TRAJETOS, index_col="janela_key")["trajeto"]
    )
    if out["trajeto"].isna().any():
        raise SystemExit(
            f"{out['trajeto'].isna().sum()} janelas sem trajeto: {TRAJETOS} não é da mesma execução do 02_sessoes.ipynb"
        )

    ## FICHEIRO TEMPORÁRIO PRIMEIRO, PARA UMA EXECUÇÃO INTERROMPIDA NUNCA DEIXAR UM CSV A MEIO
    saida = RAIZ / args.saida
    saida.parent.mkdir(parents=True, exist_ok=True)
    tmp = saida.with_name(saida.name + ".part")
    out.to_csv(tmp, index=False)
    tmp.replace(saida)
    print(
        f"\n{len(out):,} janelas -> {saida} (model_version {out['model_version'].iat[0]})"
    )


if __name__ == "__main__":
    main()
