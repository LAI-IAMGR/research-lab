| dataset | alvo | modelo | accuracy | balanced_accuracy | precision_macro | recall_macro | f1_macro | f1_weighted |
|---|---|---|---|---|---|---|---|---|
| PCA | road_condition | CNN-LSTM | 0.514 | 0.466 | 0.438 | 0.466 | 0.441 | 0.525 |
| PCA | road_group | CNN-LSTM | 0.803 | 0.797 | 0.776 | 0.797 | 0.784 | 0.805 |
| PCA | speed_compliance | CNN-LSTM | 0.776 | 0.565 | 0.498 | 0.565 | 0.520 | 0.799 |
| PCA | surface_type | CNN 1D | 0.976 | 0.593 | 0.572 | 0.593 | 0.582 | 0.976 |
| PCA | traffic_flow | Transformer | 0.822 | 0.831 | 0.798 | 0.831 | 0.810 | 0.826 |
| Sem PCA | road_condition | Transformer | 0.497 | 0.470 | 0.444 | 0.470 | 0.444 | 0.515 |
| Sem PCA | road_group | LSTM | 0.806 | 0.792 | 0.784 | 0.792 | 0.787 | 0.804 |
| Sem PCA | speed_compliance | Random Forest | 0.878 | 0.531 | 0.719 | 0.531 | 0.584 | 0.859 |
| Sem PCA | surface_type | CNN-LSTM | 0.976 | 0.609 | 0.571 | 0.609 | 0.588 | 0.978 |
| Sem PCA | traffic_flow | Random Forest | 0.844 | 0.851 | 0.820 | 0.851 | 0.833 | 0.846 |
