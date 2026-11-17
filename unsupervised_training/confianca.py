"""Confiança da classe de cada janela (o `_conf` da API), partilhada pelo 05_clusters e pelo prever.py.

O K-means não dá probabilidades. A pertença a cada cluster é a de uma mistura de gaussianas esféricas com os
centróides do K-means (o K-means é o limite dessa mistura): p_k ∝ exp(-d_k² / T), somada nos clusters com o mesmo
nome (`urbano fluido` e `urbano fluido 2` são a mesma classe).

A temperatura T é calibrada no 05_clusters, nas sessões de validação: cada janela é codificada várias vezes com as
perturbações a que o encoder foi treinado para ser indiferente (máscara aleatória de instantes e dropout; no
tráfego também o OBD apagado e a reamostragem do GPS) e conta-se em quantas fica na mesma classe. Fica a T que torna
a pertença mais parecida com essa fração (menor erro quadrático, como o Brier score): conf = 0.7 quer dizer "em ~70 %
das perturbações a janela fica na mesma classe". É uma medida de quão perto da fronteira a janela está, não de quão
separados estão os clusters (isso é a silhouette).

Porquê: a pertença anterior (1 / d², como no fuzzy c-means com m = 2) fica quase igual em todos os clusters com
vetores de 320 dimensões. No 2.º treino completo tinha mediana 0.37 e máximo 0.45 nos dois alvos, e com o CONF_MIN
da API todas as janelas apareciam como unknown.
"""

import re

import numpy as np

TEMPERATURAS = np.geomspace(1e-5, 1.0, 101)


def nome_base(nome):
    """'urbano fluido 2' -> 'urbano fluido': os clusters a mais com o mesmo nome são a mesma classe."""
    return re.sub(r" \d+$", "", nome)


def pertenca(d2, temperatura, nomes):
    """Classe e confiança de cada janela.

    d2: (n, K) distâncias ao quadrado aos centróides; nomes: o nome de cada cluster (K). A classe é o nome base do
    cluster mais próximo (o do K-means) e a confiança é a pertença somada nos clusters dessa classe."""
    d2 = np.asarray(d2, dtype=np.float64)
    bases = np.array([nome_base(n) for n in nomes])
    lo = -d2 / temperatura
    p = np.exp(lo - lo.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    classe = bases[d2.argmin(axis=1)]
    conf = np.zeros(len(d2))
    for b in np.unique(bases):
        sel = classe == b
        conf[sel] = p[sel][:, bases == b].sum(axis=1)
    return classe, conf


def calibrar_temperatura(d2, nomes, concordancia, temperaturas=TEMPERATURAS):
    """A temperatura cuja pertença mais se aproxima da concordância medida (fração de perturbações em que cada
    janela fica na mesma classe). Devolve (temperatura, erro quadrático médio)."""
    erros = [np.mean((pertenca(d2, t, nomes)[1] - concordancia) ** 2) for t in temperaturas]
    i = int(np.argmin(erros))
    if i in (0, len(temperaturas) - 1):
        print(f"AVISO: a temperatura calibrada ficou no limite da grelha ({temperaturas[i]:.1e})")
    return float(temperaturas[i]), float(erros[i])
