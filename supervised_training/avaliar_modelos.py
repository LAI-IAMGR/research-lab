"""Avalia os modelos guardados em models/ e gera as métricas, tabelas e gráficos para o relatório.

Uso (no environment iamgr, na raiz do repositório):
    python avaliar_modelos.py               # todos os modelos de models/
    python avaliar_modelos.py --saida pasta # outra pasta de resultados (default: resultados)
    python avaliar_modelos.py --modelos pasta  # outra pasta de modelos (default: models)

Não treina nada: carrega cada modelo, refaz as janelas/sequências como no 04_treino.ipynb e avalia no
conjunto de teste da coluna split (o mesmo do treino). O tempo de treino e as curvas de treino não se
conseguem recuperar daqui (só existem enquanto o 04_treino.ipynb corre).

Gera em <saida>/:
    metricas.csv                  uma linha por dataset x alvo x modelo
    metricas_por_classe.csv       precision / recall / F1 / suporte de cada classe
    f1_macro.csv | .md | .tex     F1 macro: linhas alvo x modelo, colunas PCA / Sem PCA
    melhores_modelos.csv | .md | .tex
    graficos/f1_macro_pca_vs_sem_pca.png
    graficos/heatmap_f1_macro_<dataset>.png
    graficos/f1_vs_inferencia.png
    graficos/f1_por_classe_<dataset>.png  (melhor modelo de cada alvo)
    matrizes_confusao/<dataset>_<alvo>_<modelo>.png
"""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch import nn

RAIZ = Path(__file__).resolve().parent
MODELS_DIR = RAIZ / "models"

## IGUAL AO 04_treino.ipynb
DATASETS = {
    "PCA": "datasets/processados/pca_principal.csv",
    "Sem PCA": "datasets/processados/sem_pca.csv",
}
TARGETS = [
    "road_group",
    "surface_type",
    "road_condition",
    "speed_compliance",
    "traffic_flow",
]
MODELOS = [
    "Logistic Regression",
    "Random Forest",
    "MLP",
    "CNN 1D",
    "LSTM",
    "GRU",
    "CNN-LSTM",
    "Transformer",
]
GROUP_COL = "session_id"
SPLIT_COL = "split"
BATCH_SIZE = 512

## CORES (UMA POR DATASET; HEATMAPS EM AZUL SEQUENCIAL)
COR_DATASET = {"PCA": "#2a78d6", "Sem PCA": "#eb6834"}
TINTA, TINTA_2, GRELHA, EIXO = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.edgecolor": EIXO,
        "axes.labelcolor": TINTA_2,
        "axes.titlecolor": TINTA,
        "axes.titlesize": 10,
        "xtick.color": TINTA_2,
        "ytick.color": TINTA_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRELHA,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


## ARQUITETURAS: TÊM DE SER IGUAIS ÀS DO 04_treino.ipynb PARA O state_dict CARREGAR
## (OS ARGUMENTOS EXTRA, COMO kernel E camadas, SÃO DO procurar_hiperparametros.py; OS DEFAULTS DÃO A REDE DO NOTEBOOK)
class CNN1D(nn.Module):
    def __init__(self, n_feat, n_classes, hidden=64, dropout=0.3, kernel=3, camadas=2):
        super().__init__()
        self.conv = nn.Sequential(
            *[
                m
                for k in range(camadas)
                for m in (
                    nn.Conv1d(
                        n_feat if k == 0 else hidden,
                        hidden,
                        kernel_size=kernel,
                        padding=kernel // 2,
                    ),
                    nn.BatchNorm1d(hidden),
                    nn.ReLU(),
                )
            ]
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        return self.head(h[:, :, x.shape[1] // 2])


class LSTMNet(nn.Module):
    def __init__(self, n_feat, n_classes, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            n_feat,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, x.shape[1] // 2])


class GRUNet(nn.Module):
    def __init__(self, n_feat, n_classes, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            n_feat,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h[:, x.shape[1] // 2])


class CNNLSTM(nn.Module):
    def __init__(self, n_feat, n_classes, hidden=64, dropout=0.3, kernel=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, hidden, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.head(h[:, x.shape[1] // 2])


class TransformerNet(nn.Module):
    def __init__(
        self,
        n_feat,
        n_classes,
        seq_len=9,
        d_model=64,
        heads=4,
        layers=2,
        dropout=0.2,
        ff_mult=2,
    ):
        super().__init__()
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        camada = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            camada, num_layers=layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x):
        padding = x[:, :, -1] == 0
        h = self.encoder(self.proj(x) + self.pos, src_key_padding_mask=padding)
        return self.head(h[:, x.shape[1] // 2])


ARQUITETURAS = {
    "CNN 1D": CNN1D,
    "LSTM": LSTMNet,
    "GRU": GRUNet,
    "CNN-LSTM": CNNLSTM,
    "Transformer": TransformerNet,
}


def construir_modelo(guardado):
    """A rede de um .pt guardado, já com os pesos. "hparams" só existe nos modelos do procurar_hiperparametros.py."""
    extra = dict(guardado.get("hparams", {}))
    if guardado["modelo_nome"] == "Transformer":
        extra["seq_len"] = guardado["seq_len"]
    modelo = ARQUITETURAS[guardado["modelo_nome"]](
        guardado["n_feat"], len(guardado["classes"]), **extra
    )
    modelo.load_state_dict(guardado["state_dict"])
    return modelo.eval()


def nome_ficheiro(*partes):
    return "_".join(p.lower().replace(" ", "_").replace("-", "_") for p in partes)


def construir_sequencias(X, grupos, seq_len):
    # IGUAL AO 04_treino.ipynb: JANELAS CENTRADAS DENTRO DE CADA SESSÃO, PADDING A ZEROS + CANAL DE MÁSCARA
    meio = seq_len // 2
    Xm = np.hstack([X, np.ones((len(X), 1), np.float32)])
    seqs = np.zeros((len(X), seq_len, Xm.shape[1]), np.float32)
    inicio = np.r_[0, np.flatnonzero(grupos[1:] != grupos[:-1]) + 1, len(X)]
    for a, b in zip(inicio[:-1], inicio[1:]):
        pad = np.zeros((meio, Xm.shape[1]), np.float32)
        s = np.vstack([pad, Xm[a:b], pad])
        seqs[a:b] = np.lib.stride_tricks.sliding_window_view(
            s, seq_len, axis=0
        ).transpose(0, 2, 1)
    return seqs


def prever(guardado, df, idx_test, cache_seqs):
    X = df[guardado["features"]].to_numpy(np.float32)
    if guardado["tipo"] == "sklearn":
        t0 = time.time()
        pred = guardado["modelo"].predict(X[idx_test])
        return pred, time.time() - t0
    ## A CHAVE TEM AS FEATURES: COM PCA A PROCURA PODE ESCOLHER SÓ AS PRIMEIRAS k COMPONENTES
    chave = (guardado["seq_len"], tuple(guardado["features"]))
    if chave not in cache_seqs:
        cache_seqs[chave] = construir_sequencias(
            X, df[GROUP_COL].to_numpy(), guardado["seq_len"]
        )
    seqs = cache_seqs[chave][idx_test]
    modelo = construir_modelo(guardado)
    t0 = time.time()
    with torch.no_grad():
        pred = torch.cat(
            [
                modelo(torch.from_numpy(seqs[i : i + BATCH_SIZE])).argmax(1)
                for i in range(0, len(seqs), BATCH_SIZE)
            ]
        ).numpy()
    return pred, time.time() - t0


def carregar(caminho):
    if caminho.suffix == ".pt":
        return torch.load(caminho, map_location="cpu", weights_only=False)
    return joblib.load(caminho)


def avaliar_tudo(saida, pasta_modelos=MODELS_DIR):
    linhas, por_classe, matrizes = [], [], {}
    for nome_ds, caminho_ds in DATASETS.items():
        caminho_ds = RAIZ / caminho_ds
        if not caminho_ds.exists():
            print(f"{nome_ds}: {caminho_ds} não existe, ignorado")
            continue
        df = pd.read_csv(caminho_ds, low_memory=False)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        teste = (df[SPLIT_COL] == "teste").to_numpy()
        cache_seqs = {}  # AS SEQUÊNCIAS SÃO AS MESMAS PARA TODOS OS ALVOS DO DATASET

        for target in TARGETS:
            for nome in MODELOS:
                base = pasta_modelos / nome_ficheiro(nome_ds, target, nome)
                caminho = next(
                    (
                        p
                        for p in (base.with_suffix(".joblib"), base.with_suffix(".pt"))
                        if p.exists()
                    ),
                    None,
                )
                if caminho is None:
                    continue
                guardado = carregar(caminho)
                em_falta = set(guardado["features"]) - set(df.columns)
                if em_falta:
                    print(
                        f"AVISO {caminho.name}: {len(em_falta)} features não estão no dataset atual, ignorado"
                    )
                    continue

                ## LABELS COMO NO TREINO: AS CLASSES GUARDADAS DÃO A ORDEM DOS ÍNDICES
                classes = guardado["classes"]
                y_txt = df[target].astype("string")
                idx_test = np.flatnonzero(y_txt.notna().to_numpy() & teste)
                mapa = {c: k for k, c in enumerate(classes)}
                y_true = y_txt.iloc[idx_test].map(mapa)
                if y_true.isna().any():
                    print(
                        f"AVISO {caminho.name}: classes do teste fora das classes do modelo, ignorado"
                    )
                    continue
                y_true = y_true.to_numpy(int)

                y_pred, inferencia_s = prever(guardado, df, idx_test, cache_seqs)
                linha = {
                    "dataset": nome_ds,
                    "alvo": target,
                    "modelo": nome,
                    "accuracy": accuracy_score(y_true, y_pred),
                    "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                    "precision_macro": precision_score(
                        y_true, y_pred, average="macro", zero_division=0
                    ),
                    "recall_macro": recall_score(
                        y_true, y_pred, average="macro", zero_division=0
                    ),
                    "f1_macro": f1_score(
                        y_true, y_pred, average="macro", zero_division=0
                    ),
                    "f1_weighted": f1_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    ),
                    "inferencia_ms_por_janela": 1000 * inferencia_s / len(idx_test),
                    "n_teste": len(idx_test),
                    "n_features": len(guardado["features"]),
                    "tamanho_mb": caminho.stat().st_size / 2**20,
                }
                linhas.append(linha)
                print(
                    f"{nome_ds:8} | {target:16} | {nome:19} | F1 macro {linha['f1_macro']:.3f} | "
                    f"accuracy {linha['accuracy']:.3f}"
                )

                p, r, f, s = precision_recall_fscore_support(
                    y_true, y_pred, labels=range(len(classes)), zero_division=0
                )
                por_classe += [
                    {
                        "dataset": nome_ds,
                        "alvo": target,
                        "modelo": nome,
                        "classe": c,
                        "precision": p[k],
                        "recall": r[k],
                        "f1": f[k],
                        "suporte": s[k],
                    }
                    for k, c in enumerate(classes)
                ]
                matrizes[(nome_ds, target, nome)] = (
                    confusion_matrix(y_true, y_pred, labels=range(len(classes))),
                    classes,
                )
                del guardado
    return pd.DataFrame(linhas), pd.DataFrame(por_classe), matrizes


## TABELAS
def tabela_md(df, fmt="{:.3f}"):
    df = df.reset_index()
    cel = lambda v: (
        fmt.format(v)
        if isinstance(v, (float, np.floating)) and not np.isnan(v)
        else ("-" if pd.isna(v) else str(v))
    )
    linhas = [
        "| " + " | ".join(map(str, df.columns)) + " |",
        "|" + "---|" * len(df.columns),
    ]
    linhas += [
        "| " + " | ".join(cel(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join(linhas) + "\n"


def guardar_tabela(df, saida, nome):
    df.to_csv(saida / f"{nome}.csv", encoding="utf-8-sig")
    (saida / f"{nome}.md").write_text(tabela_md(df), encoding="utf-8")
    df.style.format(
        "{:.3f}", na_rep="-", subset=df.select_dtypes("number").columns
    ).to_latex(saida / f"{nome}.tex", hrules=True)


## GRÁFICOS
def grafico_pca_vs_sem_pca(m, pasta):
    datasets = [d for d in DATASETS if d in m["dataset"].unique()]
    alvos = [t for t in TARGETS if t in m["alvo"].unique()]
    fig, axes = plt.subplots(
        len(alvos), 1, figsize=(8, 2.2 * len(alvos)), sharex=True, squeeze=False
    )
    x = np.arange(len(MODELOS))
    largura = 0.8 / len(datasets)
    for ax, alvo in zip(axes[:, 0], alvos):
        for k, ds in enumerate(datasets):
            v = (
                m[(m["alvo"] == alvo) & (m["dataset"] == ds)]
                .set_index("modelo")["f1_macro"]
                .reindex(MODELOS)
            )
            barras = ax.bar(
                x + (k - (len(datasets) - 1) / 2) * largura,
                v,
                largura - 0.03,
                color=COR_DATASET.get(ds),
                label=ds,
            )
            ax.bar_label(barras, fmt="%.2f", fontsize=6.5, color=TINTA_2, padding=1)
        ax.set_title(alvo, loc="left")
        ax.set_ylabel("F1 macro")
        ax.set_ylim(0, 1.08)
    axes[-1, 0].set_xticks(x, MODELOS, rotation=20, ha="right")
    axes[0, 0].legend(ncols=len(datasets), loc="lower right", bbox_to_anchor=(1, 1.02))
    fig.suptitle(
        "F1 macro no teste, por alvo e modelo",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TINTA,
    )
    fig.tight_layout()
    fig.savefig(pasta / "f1_macro_pca_vs_sem_pca.png")
    plt.close(fig)


def grafico_heatmap(m, pasta):
    for ds, g in m.groupby("dataset"):
        t = g.pivot(index="alvo", columns="modelo", values="f1_macro")
        t = t.reindex(
            index=[a for a in TARGETS if a in t.index],
            columns=[c for c in MODELOS if c in t.columns],
        )
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(t) + 1.4))
        ax.imshow(t.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for (i, j), v in np.ndenumerate(t.to_numpy()):
            if not np.isnan(v):
                negrito = v == np.nanmax(t.to_numpy()[i])
                ax.text(
                    j,
                    i,
                    f"{v:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > 0.6 else TINTA,
                    fontweight="bold" if negrito else "normal",
                )
        ax.set_xticks(range(t.shape[1]), t.columns, rotation=20, ha="right")
        ax.set_yticks(range(t.shape[0]), t.index)
        ax.set_title(
            f"F1 macro no teste - {ds} (a negrito: melhor modelo do alvo)", loc="left"
        )
        for s in ax.spines.values():
            s.set_visible(False)
        fig.savefig(pasta / f"heatmap_f1_macro_{nome_ficheiro(ds)}.png")
        plt.close(fig)


def grafico_f1_vs_inferencia(m, pasta):
    # UM PAINEL POR DATASET; F1 MACRO MÉDIO DOS ALVOS vs TEMPO DE INFERÊNCIA MÉDIO
    media = (
        m.groupby(["dataset", "modelo"])[["f1_macro", "inferencia_ms_por_janela"]]
        .mean()
        .reset_index()
    )
    datasets = [d for d in DATASETS if d in media["dataset"].unique()]
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(5 * len(datasets), 3.6), sharey=True, squeeze=False
    )
    for ax, ds in zip(axes[0], datasets):
        g = media[media["dataset"] == ds]
        ax.scatter(
            g["inferencia_ms_por_janela"],
            g["f1_macro"],
            s=40,
            color=COR_DATASET.get(ds),
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
        ## RÓTULOS: QUANDO DOIS PONTOS TÊM F1 MUITO PRÓXIMO, UM RÓTULO VAI PARA CIMA E O OUTRO PARA BAIXO
        anterior = None
        for k, (_, r) in enumerate(g.sort_values("f1_macro").iterrows()):
            perto = anterior is not None and r["f1_macro"] - anterior < 0.006
            anterior = r["f1_macro"]
            ax.annotate(
                r["modelo"],
                (r["inferencia_ms_por_janela"], r["f1_macro"]),
                xytext=(-5, 4) if perto else (5, -9 if k % 2 else 3),
                ha="right" if perto else "left",
                textcoords="offset points",
                fontsize=7.5,
                color=TINTA_2,
            )
        ax.set_xscale("log")
        ax.grid(True, axis="both")
        ax.set_title(ds, loc="left")
        ax.set_xlabel("inferência (ms por janela, escala log)")
    axes[0, 0].set_ylabel("F1 macro médio dos alvos")
    fig.suptitle(
        "Qualidade vs custo de inferência (CPU)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TINTA,
    )
    fig.tight_layout()
    fig.savefig(pasta / "f1_vs_inferencia.png")
    plt.close(fig)


def grafico_f1_por_classe(m, pc, pasta):
    # F1 DE CADA CLASSE DO MELHOR MODELO DE CADA ALVO
    for ds, g in m.groupby("dataset"):
        melhores = g.loc[g.groupby("alvo")["f1_macro"].idxmax()].set_index("alvo")
        alvos = [a for a in TARGETS if a in melhores.index]
        fig, axes = plt.subplots(
            1, len(alvos), figsize=(3 * len(alvos), 3.4), sharey=True, squeeze=False
        )
        for ax, alvo in zip(axes[0], alvos):
            modelo = melhores.loc[alvo, "modelo"]
            c = pc[
                (pc["dataset"] == ds) & (pc["alvo"] == alvo) & (pc["modelo"] == modelo)
            ]
            barras = ax.bar(c["classe"], c["f1"], 0.7, color=COR_DATASET.get(ds))
            ax.bar_label(
                barras,
                labels=[f"{f:.2f}\nn={s}" for f, s in zip(c["f1"], c["suporte"])],
                fontsize=6.5,
                color=TINTA_2,
                padding=1,
            )
            ax.set_title(f"{alvo}\n{modelo}", loc="left", fontsize=9)
            ax.set_ylim(0, 1.2)
            ax.tick_params(axis="x", rotation=30, labelsize=7.5)
        axes[0, 0].set_ylabel("F1 da classe")
        fig.suptitle(
            f"F1 por classe do melhor modelo de cada alvo - {ds}",
            x=0.01,
            ha="left",
            fontsize=11,
            color=TINTA,
        )
        fig.tight_layout()
        fig.savefig(pasta / f"f1_por_classe_{nome_ficheiro(ds)}.png")
        plt.close(fig)


def graficos_matrizes(matrizes, pasta):
    for (ds, alvo, modelo), (cm, classes) in matrizes.items():
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        n = len(classes)
        fig, ax = plt.subplots(figsize=(1.0 * n + 2, 0.9 * n + 1.6))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(norm):
            ax.text(
                j,
                i,
                f"{v:.2f}\n({cm[i, j]})",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if v > 0.6 else TINTA,
            )
        ax.set_xticks(range(n), classes, rotation=30, ha="right")
        ax.set_yticks(range(n), classes)
        ax.set(xlabel="previsto", ylabel="real")
        ax.set_title(f"{modelo} - {alvo} ({ds}, teste)", loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.savefig(pasta / f"{nome_ficheiro(ds, alvo, modelo)}.png")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--saida", default="resultados", help="pasta onde ficam os resultados"
    )
    parser.add_argument(
        "--modelos", default="models", help="pasta com os modelos a avaliar"
    )
    args = parser.parse_args()

    saida = RAIZ / args.saida
    (saida / "graficos").mkdir(parents=True, exist_ok=True)
    (saida / "matrizes_confusao").mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    m, pc, matrizes = avaliar_tudo(saida, RAIZ / args.modelos)
    assert len(m), "nenhum modelo avaliado"
    m.to_csv(saida / "metricas.csv", index=False, encoding="utf-8-sig")
    pc.to_csv(saida / "metricas_por_classe.csv", index=False, encoding="utf-8-sig")

    f1 = m.pivot_table(index=["alvo", "modelo"], columns="dataset", values="f1_macro")
    f1 = f1.reindex(
        pd.MultiIndex.from_product([TARGETS, MODELOS], names=["alvo", "modelo"])
    ).dropna(how="all")
    guardar_tabela(f1, saida, "f1_macro")

    metricas = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
    ]
    melhores = m.loc[m.groupby(["dataset", "alvo"])["f1_macro"].idxmax()].set_index(
        ["dataset", "alvo"]
    )
    guardar_tabela(melhores[["modelo"] + metricas], saida, "melhores_modelos")

    grafico_pca_vs_sem_pca(m, saida / "graficos")
    grafico_heatmap(m, saida / "graficos")
    grafico_f1_vs_inferencia(m, saida / "graficos")
    grafico_f1_por_classe(m, pc, saida / "graficos")
    graficos_matrizes(matrizes, saida / "matrizes_confusao")

    print(f"\n{len(m)} modelos avaliados; resultados em {saida}")
    print(
        "\nMelhor modelo de cada alvo:\n"
        + melhores[["modelo", "f1_macro", "accuracy"]].round(3).to_string()
    )


if __name__ == "__main__":
    main()
