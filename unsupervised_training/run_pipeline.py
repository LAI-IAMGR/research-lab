"""Corre o pipeline não supervisionado: fetch -> sessões -> limpeza (-> TS2Vec -> clusters).

Uso (no environment iamgr, dentro de unsupervised_training/):
    python run_pipeline.py                  # fetch, sessões e limpeza
    python run_pipeline.py --treino         # ... e no fim o 04_representacao (TS2Vec) e o 05_clusters (K-means)
    python run_pipeline.py --desde clusters # só refaz os clusters (sem treinar o TS2Vec outra vez)
    python run_pipeline.py --desde limpeza  # começa num passo (sem voltar a fazer o fetch)
    python run_pipeline.py --sem-outputs    # não guarda os outputs nos notebooks
    python run_pipeline.py --prever         # fetch, sessões e limpeza com a normalização do modelo, para o prever.py
    python run_pipeline.py --desde sessoes --prever

Cada notebook corre por ordem e o pipeline para no primeiro erro, para nenhum passo
usar ficheiros desatualizados de um passo que falhou.

Com --prever não há treino: o 03_limpeza usa as estatísticas de models/normalizacao.json (as do treino do
encoder) e escreve as sequências em datasets/prever/, sem tocar nas do treino. Depois: o prever.py do
supervised_training (a base com todas as janelas) e o prever.py desta pasta (ver o prever.py).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

RAIZ = Path(__file__).resolve().parent
NOTEBOOKS = RAIZ / "notebooks"

PASSOS = {
    "fetch": "01_fetch_telemetry.ipynb",
    "sessoes": "02_sessoes.ipynb",
    "limpeza": "03_limpeza.ipynb",
    "representacao": "04_representacao.ipynb",
    "clusters": "05_clusters.ipynb",
}
TREINO = ["representacao", "clusters"]   # só correm com --treino ou com --desde num deles


class ClienteComProgresso(NotebookClient):
    """Mostra no terminal, enquanto corre, o que cada célula escreve com print (ex.: o progresso do OSM)."""

    def output(self, outs, msg, display_id, cell_index):
        if msg["msg_type"] == "stream":
            sys.stdout.write(msg["content"]["text"])
            sys.stdout.flush()
        return super().output(outs, msg, display_id, cell_index)


def correr(notebook, guardar):
    caminho = NOTEBOOKS / notebook
    # utf-8 explícito: no Windows o default é cp1252 e os acentos dos notebooks rebentam a leitura
    with caminho.open(encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    n_celulas = sum(c.cell_type == "code" for c in nb.cells)
    contador = iter(range(1, n_celulas + 1))

    def inicio_celula(cell, cell_index):
        if cell.cell_type == "code":
            print(f"\n    [célula {next(contador)}/{n_celulas}]", flush=True)

    cliente = ClienteComProgresso(nb, timeout=None, kernel_name="python3", on_cell_start=inicio_celula,
                                  resources={"metadata": {"path": str(RAIZ)}})
    try:
        cliente.execute()
    finally:
        # guarda também quando falha, para se ver no notebook a célula com o erro
        if guardar:
            with caminho.open("w", encoding="utf-8", newline="\n") as f:
                nbformat.write(nb, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--treino", action="store_true", help="corre também o 04_representacao e o 05_clusters no fim")
    parser.add_argument("--desde", choices=list(PASSOS), default="fetch", help="passo onde começar")
    parser.add_argument("--sem-outputs", action="store_true", help="não guarda os outputs nos notebooks")
    parser.add_argument("--prever", action="store_true",
                        help="prepara os dados novos para o prever.py com a normalização do modelo (sem treino)")
    args = parser.parse_args()

    if args.prever:
        if args.treino or args.desde in TREINO:
            parser.error("--prever não treina: não junta com --treino nem com --desde representacao / clusters")
        normalizacao = RAIZ / "models" / "normalizacao.json"
        if not normalizacao.exists():
            parser.error(f"{normalizacao} não existe: treina primeiro (o 05_clusters guarda-o com o K-means)")
        # o kernel dos notebooks herda o ambiente: o 03_limpeza lê esta variável
        os.environ["NORMALIZACAO_MODELO"] = str(normalizacao)

    # numa consola/pipe em cp1252 um carácter como "←" num print de um notebook não pode parar o pipeline
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")

    nomes = list(PASSOS) if args.treino or args.desde in TREINO else [p for p in PASSOS if p not in TREINO]
    nomes = nomes[nomes.index(args.desde):] if args.desde in nomes else [args.desde]

    inicio_total = time.time()
    for nome in nomes:
        notebook = PASSOS[nome]
        print(f"==> {nome}: {notebook}", flush=True)
        t0 = time.time()
        try:
            correr(notebook, guardar=not args.sem_outputs)
        except CellExecutionError as e:
            print(f"\nERRO em {notebook} ({time.time() - t0:.0f} s):\n{e}", file=sys.stderr)
            print("pipeline parado; os passos seguintes não correram", file=sys.stderr)
            sys.exit(1)
        print(f"    ok ({time.time() - t0:.0f} s)", flush=True)

    print(f"\npipeline concluído em {time.time() - inicio_total:.0f} s")
    if args.prever:
        print("sequências em datasets/prever/; a seguir: ../supervised_training/prever.py e depois prever.py")


if __name__ == "__main__":
    main()
