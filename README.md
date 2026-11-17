# IAMGR

Inteligência Artificial aplicada à Mobilidade Rodoviária

### Estrutura

```
research-lab/
├── shared/                   # comum às duas abordagens
│   ├── datasets/
│   │   ├── brutos/           # telemetry_YYYY-MM-DD.csv (01_fetch_telemetry)
│   │   ├── cache_osm/        # estradas do Overpass por quadrado (ignorado pelo git)
│   │   ├── janelas/          # janelas, trajetos, sessões, veículos (02_sessoes)
│   │   └── previsoes/        # previsoes_nao_supervisionado.csv para a API (unsupervised_training/prever.py)
│   └── docs/
├── supervised_training/      # investigação inicial: classificação com labels de regras/OSM
└── unsupervised_training/    # nova abordagem: os modelos descobrem as classes sozinhos
```

Cada abordagem tem os seus `notebooks/`, scripts, `datasets/processados/`, `models/` e `resultados/`.
Os caminhos são relativos à pasta da abordagem (os dados comuns estão em `../shared/datasets/`),
por isso os comandos correm dentro de `supervised_training/` ou `unsupervised_training/`.

- [supervised_training/README.md](supervised_training/README.md): pipeline, procura de hiperparâmetros e previsões da abordagem supervisionada.
- [unsupervised_training/README.md](unsupervised_training/README.md): plano da abordagem não supervisionada.

### Como começar

Não têm environment:

- conda env create --file environment.yaml
- conda activate iamgr

Têm environment:

- conda activate iamgr
- conda env update --file environment.yaml --prune

Exportar env:

- conda env export > environment.yaml
