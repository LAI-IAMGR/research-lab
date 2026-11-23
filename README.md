# IAMGR

Inteligência Artificial aplicada à Mobilidade Rodoviária

### Estrutura

```
research-lab/
├── shared/                   # comum às duas abordagens
│   ├── datasets/
│   │   ├── raw/              # export de sessões do servidor (all_sessions_*.csv), adicionado à mão; fora do git
│   │   ├── osm_cache/        # estradas do Overpass por quadrado (não supervisionado; no git)
│   │   ├── cache_osm/        # o mesmo, para os notebooks do supervisionado (ignorado pelo git)
│   │   ├── janelas/          # janelas, trajetos, sessões, veículos, pontos (passo sessions)
│   │   └── previsoes/        # previsoes_nao_supervisionado.csv e traffic_profile.csv (passo predict)
│   └── docs/
├── supervised_training/      # investigação inicial (notebooks): classificação com labels de regras/OSM
└── unsupervised_training/    # abordagem atual (fonte da API): os modelos descobrem as classes sozinhos
```

Os comandos correm dentro da pasta de cada abordagem (os dados comuns estão em `../shared/datasets/`).

- [unsupervised_training/README.md](unsupervised_training/README.md): como correr tudo depois de juntar um export
  novo (`python pipeline.py run`), e [docs/pipeline.md](unsupervised_training/docs/pipeline.md) com o diagrama.
- [supervised_training/README.md](supervised_training/README.md): pipeline, procura de hiperparâmetros e previsões da
  abordagem supervisionada. Só referência: lia os CSVs diários de `shared/datasets/brutos/`, que foram apagados
  (o export de sessões tem 99,6 % dos seus registos), por isso os seus notebooks já não correm.

### Como começar

Não têm environment:

- conda env create --file environment.yaml
- conda activate iamgr

Têm environment:

- conda activate iamgr
- conda env update --file environment.yaml --prune

Exportar env:

- conda env export > environment.yaml
