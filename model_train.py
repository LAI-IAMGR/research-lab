
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

# ==================================================
# 1. CONFIGURAÇÃO
# ==================================================

FICHEIRO_CSV = "datasets/DATASETS_PROCESSADOS/pca_principal.csv"
COLUNA_ALVO = "anomaly"
PASTA_SAIDA = Path("resultados_mlp")
PASTA_SAIDA.mkdir(exist_ok=True)

SEMENTE = 42

# ==================================================
# 2. CARREGAR O CSV
# ==================================================

df = pd.read_csv(FICHEIRO_CSV)

print("Dimensão do CSV:", df.shape)
print("Colunas:", df.columns.tolist())

if COLUNA_ALVO not in df.columns:
    raise ValueError(
        f"A coluna '{COLUNA_ALVO}' não existe no CSV."
    )

df = df.dropna(subset=[COLUNA_ALVO]).copy()

# ==================================================
# 3. SEPARAR X E y
# ==================================================

y_original = df[COLUNA_ALVO].astype(str)

# Codificar as classes, incluindo classes textuais
encoder = LabelEncoder()
y = encoder.fit_transform(y_original)

if len(encoder.classes_) != 2:
    raise ValueError(
        f"Este exemplo requer classificação binária. "
        f"Classes encontradas: {encoder.classes_.tolist()}"
    )

# Usar as componentes PCA como variáveis de entrada.
# Excluir a classe e colunas identificadoras.
colunas_excluir = [
    COLUNA_ALVO,
    "session_id",
    "imei",
    "road_ref",
    "osm_way",
    "labels_manuais",
]

X = df.drop(columns=colunas_excluir, errors="ignore")
X = X.select_dtypes(include=[np.number]).copy()
X = X.replace([np.inf, -np.inf], np.nan)

# Remover colunas completamente vazias
X = X.dropna(axis=1, how="all")

if X.shape[1] == 0:
    raise ValueError("Não foram encontradas colunas numéricas.")

# Evitar que colunas constantes sejam usadas
X = X.loc[:, X.nunique(dropna=True) > 1]

print("Número de componentes/variáveis:", X.shape[1])
print("Classes:", encoder.classes_.tolist())
print("Distribuição das classes:")
print(pd.Series(y).value_counts())

# ==================================================
# 4. DIVIDIR TREINO E TESTE
# ==================================================

X_train, X_test, y_train, y_test, idx_train, idx_test = (
    train_test_split(
        X,
        y,
        df.index.to_numpy(),
        test_size=0.20,
        random_state=SEMENTE,
        stratify=y,
    )
)

# ==================================================
# 5. CRIAR E TREINAR O MLP
# ==================================================

modelo = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=64,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=SEMENTE,
    )),
])

inicio = time.time()
modelo.fit(X_train, y_train)
tempo_treino = time.time() - inicio

# ==================================================
# 6. PREVER E CALCULAR MÉTRICAS
# ==================================================

y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

metricas = {
    "modelo": "MLP_PCA",
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "f1": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, y_prob),
    "pr_auc": average_precision_score(y_test, y_prob),
    "tn": cm[0, 0],
    "fp": cm[0, 1],
    "fn": cm[1, 0],
    "tp": cm[1, 1],
    "tempo_treino_segundos": round(tempo_treino, 2),
    "n_amostras_treino": len(y_train),
    "n_amostras_teste": len(y_test),
    "n_features": X.shape[1],
}

# ==================================================
# 7. GUARDAR RESULTADOS
# ==================================================

pd.DataFrame([metricas]).to_csv(
    PASTA_SAIDA / "metricas_mlp_pca.csv",
    index=False,
    encoding="utf-8-sig",
)

