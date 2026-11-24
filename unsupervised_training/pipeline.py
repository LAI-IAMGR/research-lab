"""Unsupervised pipeline: raw telemetry CSVs -> road condition and traffic flow for the API.

Run inside unsupervised_training/, in the `iamgr` conda environment:

    python pipeline.py run                    # every step, from the raw CSVs to the API file
    python pipeline.py run --from train       # resume from a step (reuses the files the earlier steps wrote)
    python pipeline.py run --epochs 2         # quick CPU smoke test (the real training needs the GPU server)
    python pipeline.py predict                # only new predictions with the trained models
    python pipeline.py <step>                 # one step: sessions, clean, train, cluster, evaluate, predict, explain

Steps, in order (each reads what the previous one wrote; see docs/pipeline.md):
    sessions  raw CSVs -> trips, OSM roads, 200 m road segments, windows      shared/datasets/janelas/
    clean     points -> road condition and traffic sequences (train split)  artifacts/sequences/train/
    train     TS2Vec and GRU encoders per target, covered roads, oversampled  artifacts/models/encoder_*.pt
    cluster   K chosen on training-road folds, K-means + names + confidence artifacts/models/clusters_*.joblib
    evaluate  metrics without labels, profiles, benchmark, figures          results/
    predict   inference sequences + road profiles -> the API's CSV          shared/datasets/previsoes/
    explain   what the clusters follow: channel ablation, surrogate, turning results/explain_*
(explain is last so that a failure there never stops the API's file from being written.)

Not part of `run` (it calls an external service): python pipeline.py weather  -> results/weather_check.csv
(does rain change the classes? see evaluation/weather.py).
"""

import argparse
import sys
import time

from config import CONFIG

STEPS = ["sessions", "clean", "train", "cluster", "evaluate", "predict", "explain"]


def run_step(step: str, paths, epochs: int | None) -> None:
    """Import lazily: the sessions step should not need torch, and a smoke test should start fast."""
    if step == "sessions":
        from sessions.build import build_sessions
        build_sessions(paths, CONFIG)
    elif step == "clean":
        from cleaning.build import build_sequences
        from paths import TRAIN_MODE
        build_sequences(paths, CONFIG, TRAIN_MODE)
    elif step == "train":
        from training.train import train_encoders
        train_encoders(paths, CONFIG, max_epochs=epochs)
    elif step == "cluster":
        from clustering.fit import fit_clusters
        fit_clusters(paths, CONFIG)
    elif step == "evaluate":
        from evaluation.report import evaluate
        evaluate(paths, CONFIG)
    elif step == "predict":
        from inference.predict import predict
        predict(paths, CONFIG)
    elif step == "explain":
        from evaluation.explain import explain
        explain(paths, CONFIG)
    elif step == "weather":
        from evaluation.weather import weather_check
        weather_check(paths, CONFIG)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", *STEPS, "weather"], help="run = every step in order")
    parser.add_argument("--from", dest="first_step", choices=STEPS, default=STEPS[0],
                        help="with run: the step to start from")
    parser.add_argument("--epochs", type=int, default=None,
                        help="maximum TS2Vec epochs (default: the config's; 2 for a CPU smoke test)")
    args = parser.parse_args()

    from paths import Paths
    paths = Paths.from_environment()
    ## A CP1252 CONSOLE OR PIPE MUST NOT STOP THE PIPELINE ON A NON-ASCII CHARACTER
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")

    steps = STEPS[STEPS.index(args.first_step):] if args.command == "run" else [args.command]
    started = time.time()
    for step in steps:
        print(f"\n==> {step}", flush=True)
        step_started = time.time()
        run_step(step, paths, args.epochs)
        print(f"    {step} ok ({time.time() - step_started:.0f} s)", flush=True)
    print(f"\ndone in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
