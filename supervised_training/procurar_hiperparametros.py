"""Procura de hiperparâmetros de todos os modelos, treino final com os melhores e resultados novos.

Uso (no environment iamgr, na raiz do repositório; precisa do optuna: pip install optuna):
    python procurar_hiperparametros.py --rapido              # teste de fumo (minutos), em procura_hp/rapido/
    python procurar_hiperparametros.py                       # procura completa (muitas horas)
    python procurar_hiperparametros.py --workers 8           # 8 estudos em paralelo (servidor com muitos cores)
    python procurar_hiperparametros.py --pipeline limpeza    # refaz primeiro o pipeline a partir de um passo
    python procurar_hiperparametros.py --modelos LSTM "CNN-LSTM" --alvos road_group   # só uma parte
    python procurar_hiperparametros.py --so-final            # sem procurar mais: treino final com o melhor de cada estudo
    python procurar_hiperparametros.py --so-resumo           # sem treinar nada: só as tabelas e os gráficos (antes vs depois
                                                             # e o avaliar_modelos.py) dos estudos e modelos que já existem
    python procurar_hiperparametros.py --retreinar           # o que o cron corre: treina os modelos do prever.py nos dados
                                                             # atuais com os hiperparâmetros guardados, em models_producao/

No servidor, para não morrer com a sessão SSH:
    nohup python procurar_hiperparametros.py --workers 8 > procura.log 2>&1 &

Para cada dataset (PCA / Sem PCA) x alvo x modelo há um estudo do optuna (TPE + MedianPruner):
    1. procura: cada trial treina com uma configuração e é avaliado em VALIDAÇÃO, nunca no teste.
       - clássicos (Logistic Regression, Random Forest, MLP): F1 macro médio em --folds-classicos folds por sessão
         (StratifiedGroupKFold dentro do treino);
       - sequência (CNN 1D, LSTM, GRU, CNN-LSTM, Transformer): F1 macro de validação da melhor época (early stopping),
         em --folds-dl folds (1 = o mesmo split treino/validação do 04_treino.ipynb). As épocas más são podadas.
       O primeiro trial de cada estudo é a configuração do 04_treino.ipynb, para a procura partir do que já existe.
       Com PCA o número de componentes (as primeiras k) também é um hiperparâmetro.
       O otimizador também: Adam, AdamW ou SGD em mini-batches (com momentum / Nesterov) nos modelos de sequência,
       e o solver adam ou sgd no MLP. O tamanho do mini-batch é procurado em todos.
    2. treino final: a melhor configuração é treinada --seeds-final vezes (seeds diferentes) e avaliada no teste
       (média e desvio padrão). Fica guardado em models_otimizados/ o modelo com a melhor validação (no formato do
       notebook, com os hiperparâmetros, por isso o avaliar_modelos.py e o prever.py carregam-no).
    3. no fim corre o avaliar_modelos.py sobre models_otimizados/, que faz as tabelas e gráficos em resultados_otimizados/.

models/ e resultados/ (o treino sem otimização do 04_treino.ipynb) NUNCA são alterados: ficam para comparação.
models_otimizados/ e resultados_otimizados/ são reescritos sempre que se corre este script.

Os estudos ficam num journal do optuna (procura_hp/optuna_journal.log): se o processo parar, corre-se outra vez
o mesmo comando e continua onde estava. O nome do estudo tem uma impressão digital do CSV: depois de refazer a
limpeza os estudos começam do zero.

Gera em resultados_otimizados/ o mesmo que o avaliar_modelos.py e em resultados_otimizados/hiperparametros/:
    estudos/<dataset>_<alvo>_<modelo>.json   melhor configuração, validação, teste (média, desvio, por seed), importâncias
    trials/<dataset>_<alvo>_<modelo>.csv     todos os trials do estudo
    melhores_hiperparametros.csv | .md       uma linha por estudo
    importancia_hiperparametros.csv          importância (fANOVA) de cada hiperparâmetro em cada estudo
    antes_vs_depois.csv | .md                F1 macro de teste sem otimização (resultados/metricas.csv) e com
    graficos/antes_vs_depois_<dataset>.png
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier

from avaliar_modelos import (ARQUITETURAS, COR_DATASET, DATASETS, GROUP_COL, MODELOS, RAIZ, SPLIT_COL, TARGETS, TINTA,
                             TINTA_2, construir_sequencias, nome_ficheiro, plt, tabela_md)
from prever import MODELOS as MODELOS_PREVER

## IGUAL AO 04_treino.ipynb
COLS_EXCLUIR = ["anomaly", "imei", "inicio", "fim", SPLIT_COL]
VAL_FRAC = 0.2
SEED = 42
CLASSICOS = ["Logistic Regression", "Random Forest", "MLP"]

PASTA_PROCURA = RAIZ / "procura_hp"
## O TREINO SEM OTIMIZAÇÃO (04_treino.ipynb): SÓ SE LÊ, PARA COMPARAR
MODELOS_BASE, RESULTADOS_BASE = RAIZ / "models", RAIZ / "resultados"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


## ESPAÇOS DE PROCURA. O PRIMEIRO VALOR DE "BASE" É A CONFIGURAÇÃO DO 04_treino.ipynb (O PRIMEIRO TRIAL)
BASE = {
    "Logistic Regression": {"C": 1.0, "l1_ratio": 0.0, "class_weight": "balanced"},
    "Random Forest": {"n_estimators": 300, "max_depth": "None", "min_samples_leaf": 2, "max_features": "sqrt",
                      "criterion": "gini", "class_weight": "balanced_subsample"},
    "MLP": {"camadas": "128-64", "activation": "relu", "alpha": 1e-4, "solver": "adam", "learning_rate_init": 1e-3,
            "batch_size": 200, "pesos": "none"},
    "CNN 1D": {"hidden": 64, "kernel": 3, "camadas": 2, "dropout": 0.3},
    "LSTM": {"hidden": 64, "layers": 2, "dropout": 0.3},
    "GRU": {"hidden": 64, "layers": 2, "dropout": 0.3},
    "CNN-LSTM": {"hidden": 64, "kernel": 3, "dropout": 0.3},
    "Transformer": {"d_model": 64, "heads": 4, "layers": 2, "ff_mult": 2, "dropout": 0.2},
}
BASE_TREINO_DL = {"seq_len": 9, "batch_size": 128, "otimizador": "adam", "lr": 1e-3, "weight_decay": 1e-4, "pesos": "balanced",
                  "label_smoothing": 0.0, "scheduler": "constante"}
## HIPERPARÂMETROS QUE VÃO PARA O CONSTRUTOR DA REDE (O RESTO É DO TREINO)
ARGS_REDE = {"CNN 1D": ["hidden", "kernel", "camadas", "dropout"], "LSTM": ["hidden", "layers", "dropout"],
             "GRU": ["hidden", "layers", "dropout"],
             "CNN-LSTM": ["hidden", "kernel", "dropout"], "Transformer": ["d_model", "heads", "layers", "ff_mult", "dropout"]}


def espaco(trial, modelo, nome_ds, n_features):
    """Os hiperparâmetros de um trial. Também serve para reconstruir o melhor (com um FixedTrial)."""
    p = {}
    if nome_ds == "PCA":
        p["n_pcs"] = trial.suggest_int("n_pcs", 5, n_features)   # as primeiras k componentes
    s = trial
    if modelo == "Logistic Regression":
        p["C"] = s.suggest_float("C", 1e-3, 1e2, log=True)
        p["l1_ratio"] = s.suggest_categorical("l1_ratio", [0.0, 0.25, 0.5, 0.75, 1.0])
        p["class_weight"] = s.suggest_categorical("class_weight", ["balanced", "None"])
    elif modelo == "Random Forest":
        p["n_estimators"] = s.suggest_int("n_estimators", 100, 1000, step=50)
        p["max_depth"] = s.suggest_categorical("max_depth", ["None", "8", "12", "16", "24", "32"])
        p["min_samples_leaf"] = s.suggest_int("min_samples_leaf", 1, 30, log=True)
        p["max_features"] = s.suggest_categorical("max_features", ["sqrt", "log2", "0.2", "0.33", "0.5", "0.75", "1.0"])
        p["criterion"] = s.suggest_categorical("criterion", ["gini", "entropy"])
        p["class_weight"] = s.suggest_categorical("class_weight", ["balanced", "balanced_subsample", "None"])
    elif modelo == "MLP":
        p["camadas"] = s.suggest_categorical("camadas", ["64", "128", "256", "128-64", "256-128", "256-128-64", "512-256"])
        p["activation"] = s.suggest_categorical("activation", ["relu", "tanh"])
        p["alpha"] = s.suggest_float("alpha", 1e-6, 1e-1, log=True)
        ## OTIMIZADOR: ADAM OU SGD EM MINI-BATCHES (O SGD PRECISA DE UM LEARNING RATE MAIOR, POR ISSO TEM O SEU)
        p["solver"] = s.suggest_categorical("solver", ["adam", "sgd"])
        if p["solver"] == "adam":
            p["learning_rate_init"] = s.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)
        else:
            p["learning_rate_init"] = s.suggest_float("lr_sgd", 1e-3, 3e-1, log=True)
            p["momentum"] = s.suggest_float("momentum", 0.0, 0.99)
            p["nesterov"] = s.suggest_categorical("nesterov", [True, False])
            p["learning_rate"] = s.suggest_categorical("learning_rate_sgd", ["constant", "invscaling", "adaptive"])
        p["batch_size"] = s.suggest_categorical("batch_size", [64, 128, 200, 256, 512])
        p["pesos"] = s.suggest_categorical("pesos", ["none", "sqrt", "balanced"])
    else:
        ## TREINO (TODOS OS MODELOS DE SEQUÊNCIA)
        p["seq_len"] = s.suggest_categorical("seq_len", [3, 5, 7, 9, 11, 15, 21])
        p["batch_size"] = s.suggest_categorical("batch_size", [64, 128, 256, 512])
        ## OTIMIZADOR: ADAM, ADAMW OU SGD EM MINI-BATCHES (COM MOMENTUM / NESTEROV)
        p["otimizador"] = s.suggest_categorical("otimizador", ["adam", "adamw", "sgd"])
        if p["otimizador"] == "sgd":
            p["lr"] = s.suggest_float("lr_sgd", 1e-3, 3e-1, log=True)
            p["momentum"] = s.suggest_float("momentum", 0.0, 0.99)
            p["nesterov"] = s.suggest_categorical("nesterov", [True, False])
        else:
            p["lr"] = s.suggest_float("lr", 1e-4, 5e-3, log=True)
        p["weight_decay"] = s.suggest_float("weight_decay", 1e-6, 1e-1, log=True)
        p["pesos"] = s.suggest_categorical("pesos", ["balanced", "sqrt", "none"])
        p["label_smoothing"] = s.suggest_float("label_smoothing", 0.0, 0.2)
        p["scheduler"] = s.suggest_categorical("scheduler", ["constante", "plateau", "cosseno"])
        ## REDE
        p["dropout"] = s.suggest_float("dropout", 0.0, 0.5)
        if modelo in ("CNN 1D", "LSTM", "GRU", "CNN-LSTM"):
            p["hidden"] = s.suggest_categorical("hidden", [32, 64, 128, 256])
        if modelo in ("CNN 1D", "CNN-LSTM"):
            p["kernel"] = s.suggest_categorical("kernel", [3, 5, 7])
        if modelo == "CNN 1D":
            p["camadas"] = s.suggest_int("camadas", 1, 4)
        if modelo in ("LSTM", "GRU"):
            p["layers"] = s.suggest_int("layers", 1, 3)
        if modelo == "Transformer":
            p["d_model"] = s.suggest_categorical("d_model", [32, 64, 128])
            p["heads"] = s.suggest_categorical("heads", [2, 4, 8])   # todos dividem todos os d_model
            p["layers"] = s.suggest_int("layers", 1, 4)
            p["ff_mult"] = s.suggest_categorical("ff_mult", [2, 4])
    return p


def configuracao_base(modelo, nome_ds, n_features):
    p = dict(BASE[modelo]) if modelo in CLASSICOS else {**BASE_TREINO_DL, **BASE[modelo]}
    if nome_ds == "PCA":
        p["n_pcs"] = n_features
    return p


## DADOS
_cache_dados = {}


def impressao_digital(caminho):
    return hashlib.md5(Path(caminho).read_bytes()).hexdigest()[:8]


def carregar_dados(nome_ds):
    if nome_ds not in _cache_dados:
        df = pd.read_csv(RAIZ / DATASETS[nome_ds], low_memory=False)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        features = [c for c in df.columns if c not in TARGETS + COLS_EXCLUIR + [GROUP_COL]]
        _cache_dados[nome_ds] = {"df": df, "features": features, "X": df[features].to_numpy(np.float32),
                                 "grupos": df[GROUP_COL].to_numpy()}
    return _cache_dados[nome_ds]


def preparar_alvo(nome_ds, target):
    """Como o preparar_alvo do 04_treino.ipynb: o teste é o da coluna split; y = -1 nas janelas sem label."""
    info = carregar_dados(nome_ds)
    df = info["df"]
    tem_label = df[target].notna().to_numpy()
    classes = sorted(df.loc[tem_label, target].astype(str).unique().tolist())
    y = np.full(len(df), -1)
    y[tem_label] = df.loc[tem_label, target].astype(str).map({c: k for k, c in enumerate(classes)}).to_numpy()
    teste = (df[SPLIT_COL] == "teste").to_numpy()
    return {**info, "dataset": nome_ds, "target": target, "classes": classes, "y": y,
            "idx_trainval": np.flatnonzero(tem_label & ~teste), "idx_test": np.flatnonzero(tem_label & teste)}


def folds(d, k):
    """k folds treino/validação por sessão. O primeiro é o split treino/validação do 04_treino.ipynb."""
    idx, y, g = d["idx_trainval"], d["y"], d["grupos"]
    skf = StratifiedGroupKFold(n_splits=round(1 / VAL_FRAC), shuffle=True, random_state=SEED)
    return [(idx[a], idx[b]) for a, b in list(skf.split(idx, y[idx], g[idx]))[:k]]


def pesos_classes(y, n_classes, modo):
    # "balanced" COMO O compute_class_weight, MAS SEM REBENTAR QUANDO UMA CLASSE NÃO APARECE NUM FOLD
    if modo == "none":
        return np.ones(n_classes)
    w = len(y) / (n_classes * np.bincount(y, minlength=n_classes).clip(min=1))
    return np.sqrt(w) if modo == "sqrt" else w


def n_cols(d, p):
    return p.get("n_pcs", len(d["features"]))


## MODELOS CLÁSSICOS
def criar_sklearn(nome, p, seed, n_jobs):
    cw = None if p.get("class_weight") == "None" else p.get("class_weight")
    if nome == "Logistic Regression":
        return LogisticRegression(C=p["C"], l1_ratio=p["l1_ratio"], solver="lbfgs" if p["l1_ratio"] == 0 else "saga",
                                  class_weight=cw, max_iter=3000, random_state=seed)
    if nome == "Random Forest":
        mf = p["max_features"]
        return RandomForestClassifier(n_estimators=p["n_estimators"],
                                      max_depth=None if p["max_depth"] == "None" else int(p["max_depth"]),
                                      min_samples_leaf=p["min_samples_leaf"],
                                      max_features=mf if mf in ("sqrt", "log2") else float(mf),
                                      criterion=p["criterion"], class_weight=cw, n_jobs=n_jobs, random_state=seed)
    return MLPClassifier(hidden_layer_sizes=tuple(int(c) for c in p["camadas"].split("-")), activation=p["activation"],
                         alpha=p["alpha"], solver=p["solver"], learning_rate_init=p["learning_rate_init"],
                         momentum=p.get("momentum", 0.9), nesterovs_momentum=p.get("nesterov", True),
                         learning_rate=p.get("learning_rate", "constant"), batch_size=p["batch_size"],
                         early_stopping=True, n_iter_no_change=15, max_iter=500, random_state=seed)


def treinar_sklearn(nome, p, d, idx_train, seed, n_jobs):
    X = d["X"][:, :n_cols(d, p)]
    modelo = criar_sklearn(nome, p, seed, n_jobs)
    y = d["y"][idx_train]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if nome == "MLP":   # O MLP NÃO TEM class_weight: OS PESOS VÃO POR JANELA
            modelo.fit(X[idx_train], y, sample_weight=pesos_classes(y, len(d["classes"]), p["pesos"])[y])
        else:
            modelo.fit(X[idx_train], y)
    return modelo


def prever_sklearn(modelo, d, p, idx):
    return modelo.predict(d["X"][idx][:, :n_cols(d, p)])


## MODELOS DE SEQUÊNCIA
def sequencias(d, p):
    return construir_sequencias(d["X"][:, :n_cols(d, p)], d["grupos"], p["seq_len"])


def prever_dl(modelo, X):
    modelo.eval()
    with torch.no_grad():
        return torch.cat([modelo(X[i:i + 2048]).softmax(1).cpu() for i in range(0, len(X), 2048)]).numpy()


def treinar_dl(nome, p, d, seqs, idx_train, idx_val, seed, args, trial=None):
    """Adam / AdamW / SGD em mini-batches + cross entropy com pesos; fica com a época de melhor F1 macro de validação (early stopping).
    Com trial, reporta o F1 de cada época ao optuna para podar os trials maus."""
    torch.manual_seed(seed)
    n_classes = len(d["classes"])
    extra = {k: p[k] for k in ARGS_REDE[nome]}
    if nome == "Transformer":
        extra["seq_len"] = p["seq_len"]
    modelo = ARQUITETURAS[nome](seqs.shape[2], n_classes, **extra).to(DEVICE)

    Xtr = torch.from_numpy(seqs[idx_train]).to(DEVICE)
    ytr = torch.from_numpy(d["y"][idx_train]).long().to(DEVICE)
    Xval, yval = torch.from_numpy(seqs[idx_val]).to(DEVICE), d["y"][idx_val]
    w = torch.tensor(pesos_classes(d["y"][idx_train], n_classes, p["pesos"]), dtype=torch.float32, device=DEVICE)
    perda = nn.CrossEntropyLoss(weight=w, label_smoothing=p["label_smoothing"])
    ## "adam" É O DO 04_treino.ipynb (weight decay como L2); "adamw" SEPARA O WEIGHT DECAY DO GRADIENTE
    if p["otimizador"] == "sgd":
        nesterov = p["nesterov"] and p["momentum"] > 0   # O NESTEROV DO TORCH PRECISA DE MOMENTUM
        otim = torch.optim.SGD(modelo.parameters(), lr=p["lr"], momentum=p["momentum"], nesterov=nesterov,
                               weight_decay=p["weight_decay"])
    else:
        Otim = torch.optim.Adam if p["otimizador"] == "adam" else torch.optim.AdamW
        otim = Otim(modelo.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = {"plateau": lambda: torch.optim.lr_scheduler.ReduceLROnPlateau(otim, mode="max", factor=0.5,
                                                                           patience=max(2, args.paciencia // 3)),
             "cosseno": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(otim, T_max=args.epocas),
             "constante": lambda: None}[p["scheduler"]]()
    gerador = torch.Generator().manual_seed(seed)

    melhor_f1, melhor_estado, melhor_epoca, sem_melhorar = -1.0, None, 0, 0
    for epoca in range(args.epocas):
        modelo.train()
        ordem = torch.randperm(len(Xtr), generator=gerador).to(DEVICE)
        for i in range(0, len(ordem), p["batch_size"]):
            b = ordem[i:i + p["batch_size"]]
            if len(b) < 2:   # A BatchNorm NÃO TREINA COM UMA JANELA SÓ
                continue
            otim.zero_grad()
            loss = perda(modelo(Xtr[b]), ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            otim.step()
        f1_val = f1_score(yval, prever_dl(modelo, Xval).argmax(1), average="macro")
        if sched is not None:
            sched.step(f1_val) if p["scheduler"] == "plateau" else sched.step()
        if f1_val > melhor_f1:
            melhor_f1, melhor_epoca, sem_melhorar = f1_val, epoca + 1, 0
            melhor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhorar += 1
        if trial is not None:
            trial.report(f1_val, epoca)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if sem_melhorar >= args.paciencia:
            break
    modelo.load_state_dict(melhor_estado)
    return modelo, melhor_f1, melhor_epoca


## UM ESTUDO = DATASET x ALVO x MODELO
def nome_estudo(nome_ds, target, nome, args):
    return f"{nome_ds}|{target}|{nome}|{impressao_digital(RAIZ / DATASETS[nome_ds])}" + ("|rapido" if args.rapido else "")


def objetivo(nome, d, args):
    classico = nome in CLASSICOS
    particoes = folds(d, args.folds_classicos if classico else args.folds_dl)

    def f(trial):
        p = espaco(trial, nome, d["dataset"], len(d["features"]))
        f1s = []
        if classico:
            for k, (tr, va) in enumerate(particoes):
                modelo = treinar_sklearn(nome, p, d, tr, SEED, args.n_jobs)
                f1s.append(f1_score(d["y"][va], prever_sklearn(modelo, d, p, va), average="macro"))
                trial.report(float(np.mean(f1s)), k)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        else:
            seqs = sequencias(d, p)
            epocas = []
            for k, (tr, va) in enumerate(particoes):
                ## SÓ O PRIMEIRO FOLD É PODADO POR ÉPOCA (OS PASSOS DO optuna TÊM DE SER COMPARÁVEIS ENTRE TRIALS)
                _, f1_val, ep = treinar_dl(nome, p, d, seqs, tr, va, SEED, args, trial if k == 0 else None)
                f1s.append(f1_val)
                epocas.append(ep)
            trial.set_user_attr("epocas", epocas)
        trial.set_user_attr("f1_folds", [round(x, 4) for x in f1s])
        return float(np.mean(f1s))
    return f


def criar_estudo(nome_estudo_, classico, args):
    PASTA_PROCURA.mkdir(exist_ok=True)
    journal = str(PASTA_PROCURA / ("optuna_journal_rapido.log" if args.rapido else "optuna_journal.log"))
    storage = JournalStorage(JournalFileBackend(journal, lock_obj=JournalFileOpenLock(journal)))
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0 if classico else 10)
    return optuna.create_study(study_name=nome_estudo_, storage=storage, direction="maximize", load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True, group=True,
                                                                                  n_startup_trials=15),
                               pruner=pruner)


def treino_final(nome, p, d, f1_val_classico, args, rotulo):
    """Treina a configuração p --seeds-final vezes e avalia no teste. Os clássicos ficam com o F1 de validação da procura."""
    classico = nome in CLASSICOS
    tr_dl, va_dl = folds(d, 1)[0]
    seqs = None if classico else sequencias(d, p)
    finais = []
    for k in range(args.seeds_final):
        seed = SEED + k
        t0 = time.time()
        if classico:
            ## SEM EARLY STOPPING NÃO É PRECISA VALIDAÇÃO: TREINA EM TREINO + VALIDAÇÃO
            modelo = treinar_sklearn(nome, p, d, d["idx_trainval"], seed, args.n_jobs)
            treino_s, f1_val, epocas = time.time() - t0, f1_val_classico, None
            pred = prever_sklearn(modelo, d, p, d["idx_test"])
        else:
            modelo, f1_val, epocas = treinar_dl(nome, p, d, seqs, tr_dl, va_dl, seed, args)
            treino_s = time.time() - t0
            pred = prever_dl(modelo, torch.from_numpy(seqs[d["idx_test"]]).to(DEVICE)).argmax(1)
        y_test = d["y"][d["idx_test"]]
        finais.append({"seed": seed, "modelo": modelo, "f1_val": f1_val, "epocas": epocas, "treino_s": treino_s,
                       "f1_teste": f1_score(y_test, pred, average="macro"), "accuracy_teste": accuracy_score(y_test, pred)})
        print(f"[{rotulo}] final seed {seed}: validação {f1_val:.4f} | teste F1 {finais[-1]['f1_teste']:.4f}", flush=True)
    return finais


def fazer_estudo(nome_ds, target, nome, args, gpu=0):
    """Procura + treino final de um estudo. Corre num processo à parte com --workers > 1."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(args.threads)
    ## COM VÁRIAS GPUs OS ESTUDOS SÃO DISTRIBUÍDOS POR ELAS ("cuda" PASSA A SER ESTA GPU NESTE PROCESSO)
    if DEVICE.type == "cuda":
        torch.cuda.set_device(gpu % torch.cuda.device_count())
    t_inicio = time.time()
    classico = nome in CLASSICOS
    d = preparar_alvo(nome_ds, target)
    rotulo = f"{nome_ds} | {target} | {nome}"
    estudo = criar_estudo(nome_estudo(nome_ds, target, nome, args), classico, args)
    n_trials = args.trials_classicos if classico else args.trials_dl
    fim = [TrialState.COMPLETE, TrialState.PRUNED]

    ## 1. PROCURA
    if not args.so_final:
        if not estudo.trials:
            estudo.enqueue_trial(configuracao_base(nome, nome_ds, len(d["features"])))
        feitos = len(estudo.get_trials(states=fim))

        def progresso(study, t):
            n = len(study.get_trials(states=fim))
            valor = f"{t.value:.4f}" if t.value is not None else t.state.name.lower()
            melhor = f"{study.best_value:.4f}" if study.get_trials(states=[TrialState.COMPLETE]) else "-"
            dur = (t.datetime_complete - t.datetime_start).total_seconds() if t.datetime_complete else 0
            print(f"[{rotulo}] trial {n}/{n_trials}: {valor} (melhor {melhor}) {dur:.0f} s", flush=True)

        if feitos < n_trials:
            print(f"[{rotulo}] procura: {feitos} trials já feitos, faltam {n_trials - feitos}", flush=True)
            estudo.optimize(objetivo(nome, d, args), timeout=args.timeout_estudo * 60 if args.timeout_estudo else None,
                            callbacks=[optuna.study.MaxTrialsCallback(n_trials, states=fim), progresso],
                            catch=(RuntimeError, ValueError, MemoryError), gc_after_trial=True)

    completos = estudo.get_trials(states=[TrialState.COMPLETE])
    if not completos:
        print(f"[{rotulo}] ERRO: nenhum trial completo, sem treino final", flush=True)
        return None
    melhor = estudo.best_trial
    p = espaco(optuna.trial.FixedTrial(melhor.params), nome, nome_ds, len(d["features"]))

    ## 2. TREINO FINAL COM SEEDS DIFERENTES; TESTE SÓ AQUI
    finais = treino_final(nome, p, d, melhor.value, args, rotulo)

    ## GUARDA O DA MELHOR VALIDAÇÃO (ESCOLHER PELO TESTE SERIA BATOTA)
    escolhido = max(finais, key=lambda r: r["f1_val"])
    caminho = guardar(d, nome, p, escolhido, args.dir_modelos)

    try:
        importancias = optuna.importance.get_param_importances(estudo) if len(completos) >= 5 else {}
    except Exception as e:   # (fANOVA FALHA COM POUCOS TRIALS OU COM UM HIPERPARÂMETRO CONSTANTE)
        print(f"[{rotulo}] sem importâncias: {e}", flush=True)
        importancias = {}

    f1_teste = [r["f1_teste"] for r in finais]
    resumo = {"dataset": nome_ds, "alvo": target, "modelo": nome, "estudo": estudo.study_name,
              "n_trials_completos": len(completos), "n_trials_podados": len(estudo.get_trials(states=[TrialState.PRUNED])),
              "val_f1_procura": melhor.value, "trial_melhor": melhor.number,
              "val_f1_base": next((t.value for t in estudo.trials if t.number == 0 and t.value is not None), None),
              "teste_f1_media": float(np.mean(f1_teste)), "teste_f1_std": float(np.std(f1_teste)),
              "teste_f1_por_seed": f1_teste, "teste_accuracy_media": float(np.mean([r["accuracy_teste"] for r in finais])),
              "treino_s_medio": float(np.mean([r["treino_s"] for r in finais])),
              "seed_guardada": escolhido["seed"], "epocas_guardado": escolhido["epocas"],
              "parametros": p, "importancias": {k: round(v, 4) for k, v in importancias.items()},
              "modelo_guardado": str(caminho.relative_to(RAIZ)), "duracao_estudo_s": time.time() - t_inicio}
    pasta = args.dir_resultados / "hiperparametros"
    (pasta / "estudos").mkdir(parents=True, exist_ok=True)
    (pasta / "trials").mkdir(exist_ok=True)
    base = nome_ficheiro(nome_ds, target, nome)
    (pasta / "estudos" / f"{base}.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False, default=str),
                                                     encoding="utf-8")
    estudo.trials_dataframe().to_csv(pasta / "trials" / f"{base}.csv", index=False, encoding="utf-8-sig")
    print(f"[{rotulo}] FEITO em {(time.time() - t_inicio) / 60:.1f} min: validação {melhor.value:.4f} | "
          f"teste {resumo['teste_f1_media']:.4f} ± {resumo['teste_f1_std']:.4f}", flush=True)
    return resumo


def guardar(d, nome, p, final, pasta_modelos):
    """No formato do 04_treino.ipynb, mais os hiperparâmetros (hparams = argumentos da rede)."""
    pasta_modelos.mkdir(parents=True, exist_ok=True)
    base = pasta_modelos / nome_ficheiro(d["dataset"], d["target"], nome)
    comum = {"dataset": d["dataset"], "target": d["target"], "modelo_nome": nome,
             "features": d["features"][:n_cols(d, p)], "classes": d["classes"], "parametros": p,
             "seed": final["seed"], "val_f1": final["f1_val"], "origem": "procurar_hiperparametros.py"}
    if nome in CLASSICOS:
        caminho = base.with_suffix(".joblib")
        joblib.dump({**comum, "tipo": "sklearn", "modelo": final["modelo"]}, caminho)
        base.with_suffix(".pt").unlink(missing_ok=True)
    else:
        caminho = base.with_suffix(".pt")
        torch.save({**comum, "tipo": "torch", "seq_len": p["seq_len"], "n_feat": n_cols(d, p) + 1,
                    "hparams": {k: p[k] for k in ARGS_REDE[nome]},
                    "state_dict": {k: v.cpu() for k, v in final["modelo"].state_dict().items()}}, caminho)
    return caminho


def retreinar(args):
    """Treina os modelos do prever.py nos dados atuais com os hiperparâmetros da última procura (sem optuna).
    Só no fim substitui a pasta: se alguma coisa falhar, os modelos e o pré-processamento anteriores ficam intactos."""
    torch.set_num_threads(args.threads)
    novo = args.dir_modelos.with_name(args.dir_modelos.name + "_novo")
    shutil.rmtree(novo, ignore_errors=True)
    for target, (nome_ds, nome) in MODELOS_PREVER.items():
        caminho = args.dir_resultados / "hiperparametros" / "estudos" / f"{nome_ficheiro(nome_ds, target, nome)}.json"
        if not caminho.exists():
            raise SystemExit(f"{caminho} não existe: {target} precisa de um estudo de {nome_ds} | {nome}")
        resumo = json.loads(caminho.read_text(encoding="utf-8"))
        d = preparar_alvo(nome_ds, target)
        p = resumo["parametros"]
        ## DEPOIS DE REFAZER A LIMPEZA O PCA PODE TER MENOS COMPONENTES DO QUE NA PROCURA
        if "n_pcs" in p:
            p["n_pcs"] = min(p["n_pcs"], len(d["features"]))
        rotulo = f"{nome_ds} | {target} | {nome}"
        finais = treino_final(nome, p, d, resumo["val_f1_procura"], args, rotulo)
        guardar(d, nome, p, max(finais, key=lambda r: r["f1_val"]), novo)

    shutil.copy(RAIZ / "datasets/processados/preprocessamento.joblib", novo)
    shutil.rmtree(args.dir_modelos, ignore_errors=True)
    novo.replace(args.dir_modelos)
    print(f"\n{len(MODELOS_PREVER)} modelos retreinados em {args.dir_modelos}", flush=True)


## RESUMO DE TODOS OS ESTUDOS (TAMBÉM OS DE EXECUÇÕES ANTERIORES / OUTROS PROCESSOS)
def resumir(args):
    pasta = args.dir_resultados / "hiperparametros"
    resumos = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((pasta / "estudos").glob("*.json"))]
    if not resumos:
        return None
    r = pd.DataFrame(resumos)
    ordem = {(ds, t, m): k for k, (ds, t, m) in enumerate((ds, t, m) for ds in DATASETS for t in TARGETS for m in MODELOS)}
    r = r.iloc[sorted(range(len(r)), key=lambda i: ordem.get(tuple(r.loc[i, ["dataset", "alvo", "modelo"]]), 1e9))]

    tabela = r[["dataset", "alvo", "modelo", "val_f1_base", "val_f1_procura", "teste_f1_media", "teste_f1_std",
                "n_trials_completos", "n_trials_podados"]].copy()
    tabela["parametros"] = r["parametros"].map(lambda p: json.dumps(p, ensure_ascii=False))
    tabela = tabela.set_index(["dataset", "alvo", "modelo"])
    tabela.to_csv(pasta / "melhores_hiperparametros.csv", encoding="utf-8-sig")
    (pasta / "melhores_hiperparametros.md").write_text(tabela_md(tabela, "{:.4f}"), encoding="utf-8")

    imp = pd.DataFrame([{"dataset": x["dataset"], "alvo": x["alvo"], "modelo": x["modelo"], "hiperparametro": k,
                         "importancia": v} for x in resumos for k, v in x["importancias"].items()])
    if len(imp):
        imp.to_csv(pasta / "importancia_hiperparametros.csv", index=False, encoding="utf-8-sig")

    ## ANTES (SEM OTIMIZAÇÃO, resultados/metricas.csv) vs DEPOIS
    antes_csv = RESULTADOS_BASE / "metricas.csv"
    if antes_csv.exists():
        antes = pd.read_csv(antes_csv).set_index(["dataset", "alvo", "modelo"])["f1_macro"].rename("teste_f1_antes")
        comp = tabela[["teste_f1_media", "teste_f1_std"]].join(antes, how="left")
        comp["ganho"] = comp["teste_f1_media"] - comp["teste_f1_antes"]
        comp.to_csv(pasta / "antes_vs_depois.csv", encoding="utf-8-sig")
        (pasta / "antes_vs_depois.md").write_text(tabela_md(comp, "{:.4f}"), encoding="utf-8")
        grafico_antes_vs_depois(comp.reset_index(), pasta / "graficos")

    ## MODELO RECOMENDADO DE CADA ALVO: ESCOLHIDO PELA VALIDAÇÃO, NÃO PELO TESTE
    rec = r.loc[r.groupby("alvo")["val_f1_procura"].idxmax()]
    print("\nMelhor modelo de cada alvo (escolhido pela validação; para o MODELOS do prever.py):")
    for _, x in rec.iterrows():
        print(f'    "{x["alvo"]}": ("{x["dataset"]}", "{x["modelo"]}"),   # validação {x["val_f1_procura"]:.3f} | '
              f'teste {x["teste_f1_media"]:.3f} ± {x["teste_f1_std"]:.3f}')
    return tabela


def grafico_antes_vs_depois(c, pasta):
    pasta.mkdir(parents=True, exist_ok=True)
    for ds, g in c.groupby("dataset"):
        alvos = [t for t in TARGETS if t in set(g["alvo"])]
        fig, axes = plt.subplots(len(alvos), 1, figsize=(8, 2.2 * len(alvos)), sharex=True, squeeze=False)
        x = np.arange(len(MODELOS))
        for ax, alvo in zip(axes[:, 0], alvos):
            v = g[g["alvo"] == alvo].set_index("modelo").reindex(MODELOS)
            b1 = ax.bar(x - 0.2, v["teste_f1_antes"], 0.37, color="#c3c2b7", label="sem otimização (04_treino.ipynb)")
            b2 = ax.bar(x + 0.2, v["teste_f1_media"], 0.37, yerr=v["teste_f1_std"], color=COR_DATASET.get(ds),
                        error_kw={"elinewidth": 0.8, "ecolor": TINTA_2}, label="otimizado (média das seeds)")
            ax.bar_label(b1, fmt="%.2f", fontsize=6, color=TINTA_2, padding=1)
            ax.bar_label(b2, fmt="%.2f", fontsize=6, color=TINTA_2, padding=1)
            ax.set_title(alvo, loc="left")
            ax.set_ylabel("F1 macro")
            ax.set_ylim(0, 1.1)
        axes[-1, 0].set_xticks(x, MODELOS, rotation=20, ha="right")
        axes[0, 0].legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1.02))
        fig.suptitle(f"F1 macro no teste antes e depois da procura de hiperparâmetros - {ds}", x=0.01, ha="left",
                     fontsize=11, color=TINTA)
        fig.tight_layout()
        fig.savefig(pasta / f"antes_vs_depois_{nome_ficheiro(ds)}.png")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials-classicos", type=int, default=150, help="trials por estudo dos modelos clássicos")
    parser.add_argument("--trials-dl", type=int, default=60, help="trials por estudo dos modelos de sequência")
    parser.add_argument("--timeout-estudo", type=float, default=None, help="minutos máximos de procura por estudo")
    parser.add_argument("--folds-classicos", type=int, default=3, help="folds por sessão na validação dos clássicos (1-5)")
    parser.add_argument("--folds-dl", type=int, default=1, help="folds por sessão na validação dos modelos DL (1-5)")
    parser.add_argument("--epocas", type=int, default=100, help="épocas máximas dos modelos DL")
    parser.add_argument("--paciencia", type=int, default=12, help="épocas sem melhorar antes do early stopping")
    parser.add_argument("--seeds-final", type=int, default=5, help="treinos finais (seeds) da melhor configuração")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--alvos", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--modelos", nargs="+", choices=MODELOS, default=MODELOS)
    parser.add_argument("--workers", type=int, default=1, help="estudos a correr em paralelo (processos)")
    parser.add_argument("--threads", type=int, default=None, help="threads do torch por worker (default: cores / workers)")
    parser.add_argument("--n-jobs", type=int, default=None, help="cores do Random Forest por worker (default: cores / workers)")
    parser.add_argument("--so-final", action="store_true", help="não procura mais: só o treino final com o melhor de cada estudo")
    parser.add_argument("--retreinar", action="store_true",
                        help="sem procura: treina os modelos do prever.py nos dados atuais com os hiperparâmetros guardados")
    parser.add_argument("--so-resumo", action="store_true",
                        help="não treina nada: só as tabelas e os gráficos dos estudos e modelos que já existem")
    parser.add_argument("--sem-avaliar", action="store_true", help="não corre o avaliar_modelos.py no fim")
    parser.add_argument("--pipeline", choices=["fetch", "sessoes", "limpeza"], help="corre primeiro o run_pipeline.py desde este passo")
    parser.add_argument("--rapido", action="store_true",
                        help="teste de fumo: 3 trials, 3 épocas, 1 seed, em procura_hp/rapido/")
    parser.add_argument("--dir-modelos", default=None, help="pasta onde ficam os modelos (default: models_otimizados)")
    parser.add_argument("--dir-resultados", default=None, help="pasta dos resultados (default: resultados_otimizados)")
    args = parser.parse_args()

    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
    if args.rapido:
        args.trials_classicos, args.trials_dl, args.epocas, args.paciencia, args.seeds_final = 3, 3, 3, 2, 1
        args.folds_classicos = min(args.folds_classicos, 2)
    args.dir_modelos = RAIZ / (args.dir_modelos or ("procura_hp/rapido/models" if args.rapido else
                                                    "models_producao" if args.retreinar else "models_otimizados"))
    args.dir_resultados = RAIZ / (args.dir_resultados or ("procura_hp/rapido/resultados" if args.rapido else "resultados_otimizados"))
    assert args.dir_modelos.resolve() != MODELOS_BASE.resolve() and args.dir_resultados.resolve() != RESULTADOS_BASE.resolve(),         "models/ e resultados/ são o treino sem otimização: escolhe outra pasta"
    ## NO WINDOWS O ProcessPoolExecutor NÃO ACEITA MAIS DE 61 PROCESSOS
    if sys.platform == "win32" and args.workers > 61:
        print(f"--workers {args.workers} > 61 (limite do Windows): passa a 61", flush=True)
        args.workers = 61
    cores = os.cpu_count() or 1
    args.threads = args.threads or max(1, cores // args.workers)
    args.n_jobs = args.n_jobs or max(1, cores // args.workers)
    assert 1 <= args.folds_classicos <= 5 and 1 <= args.folds_dl <= 5, "folds entre 1 e 5"

    if args.pipeline:
        print(f"==> run_pipeline.py --desde {args.pipeline}", flush=True)
        subprocess.run([sys.executable, str(RAIZ / "run_pipeline.py"), "--desde", args.pipeline], check=True, cwd=RAIZ)

    if args.retreinar:
        retreinar(args)
        return

    ## OS DL PRIMEIRO: SÃO OS MAIS LENTOS, ASSIM OS WORKERS ACABAM MAIS AO MESMO TEMPO
    tarefas = [] if args.so_resumo else [(ds, t, m) for m in sorted(args.modelos, key=lambda m: m in CLASSICOS)
               for ds in args.datasets for t in args.alvos if (RAIZ / DATASETS[ds]).exists()]
    gpus = f" x {torch.cuda.device_count()} GPUs" if DEVICE.type == "cuda" else ""
    print(f"{len(tarefas)} estudos | {args.workers} workers x {args.threads} threads | device {DEVICE}{gpus} | "
          f"trials: clássicos {args.trials_classicos}, DL {args.trials_dl}", flush=True)

    t0 = time.time()
    falhados = []
    if args.workers == 1:
        for tarefa in tarefas:
            try:
                fazer_estudo(*tarefa, args)
            except Exception as e:
                falhados.append(tarefa)
                print(f"[{' | '.join(tarefa)}] FALHOU: {type(e).__name__}: {e}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futuros = {ex.submit(fazer_estudo, *tarefa, args, k): tarefa for k, tarefa in enumerate(tarefas)}
            for k, fut in enumerate(as_completed(futuros), 1):
                try:
                    fut.result()
                except Exception as e:
                    falhados.append(futuros[fut])
                    print(f"[{' | '.join(futuros[fut])}] FALHOU: {type(e).__name__}: {e}", flush=True)
                print(f"==> {k}/{len(tarefas)} estudos acabados ({(time.time() - t0) / 3600:.1f} h)", flush=True)

    ## O PRÉ-PROCESSAMENTO DO 03_limpeza.ipynb VAI COM OS MODELOS (COMO NO 04_treino.ipynb)
    prep = RAIZ / "datasets/processados/preprocessamento.joblib"
    if prep.exists():
        shutil.copy(prep, args.dir_modelos)

    resumir(args)
    if not args.sem_avaliar:
        print("\n==> avaliar_modelos.py", flush=True)
        subprocess.run([sys.executable, str(RAIZ / "avaliar_modelos.py"), "--modelos", str(args.dir_modelos),
                        "--saida", str(args.dir_resultados)], check=True, cwd=RAIZ)
    print(f"\nprocura concluída em {(time.time() - t0) / 3600:.2f} h; resultados em {args.dir_resultados}")
    if falhados:
        print(f"{len(falhados)} estudos falharam (correr outra vez retoma): {falhados}")
        sys.exit(1)


if __name__ == "__main__":
    main()
