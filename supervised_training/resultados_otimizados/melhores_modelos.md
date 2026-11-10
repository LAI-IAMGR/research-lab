| dataset | alvo | modelo | accuracy | balanced_accuracy | precision_macro | recall_macro | f1_macro | f1_weighted |
|---|---|---|---|---|---|---|---|---|
| PCA | road_condition | CNN-LSTM | 0.561 | 0.457 | 0.457 | 0.457 | 0.455 | 0.552 |
| PCA | road_group | CNN-LSTM | 0.822 | 0.789 | 0.802 | 0.789 | 0.795 | 0.819 |
| PCA | speed_compliance | LSTM | 0.852 | 0.564 | 0.597 | 0.564 | 0.578 | 0.849 |
| PCA | surface_type | CNN 1D | 0.981 | 0.582 | 0.606 | 0.582 | 0.593 | 0.980 |
| PCA | traffic_flow | Transformer | 0.838 | 0.830 | 0.819 | 0.830 | 0.823 | 0.841 |
| Sem PCA | road_condition | Transformer | 0.571 | 0.479 | 0.473 | 0.479 | 0.474 | 0.566 |
| Sem PCA | road_group | CNN-LSTM | 0.831 | 0.809 | 0.817 | 0.809 | 0.811 | 0.829 |
| Sem PCA | speed_compliance | Random Forest | 0.864 | 0.590 | 0.632 | 0.590 | 0.608 | 0.859 |
| Sem PCA | surface_type | Transformer | 0.985 | 0.603 | 0.615 | 0.603 | 0.609 | 0.984 |
| Sem PCA | traffic_flow | Random Forest | 0.850 | 0.855 | 0.828 | 0.855 | 0.839 | 0.852 |
