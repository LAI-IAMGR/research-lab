| dataset | alvo | modelo | teste_f1_media | teste_f1_std | teste_f1_antes | ganho |
|---|---|---|---|---|---|---|
| PCA | road_group | Logistic Regression | 0.6855 | 0.0000 | 0.6745 | 0.0110 |
| PCA | road_group | Random Forest | 0.7192 | 0.0015 | 0.7147 | 0.0045 |
| PCA | road_group | MLP | 0.7013 | 0.0034 | 0.7122 | -0.0109 |
| PCA | road_group | CNN 1D | 0.7705 | 0.0034 | 0.7500 | 0.0205 |
| PCA | road_group | LSTM | 0.7873 | 0.0039 | 0.7754 | 0.0119 |
| PCA | road_group | GRU | 0.7752 | 0.0110 | - | - |
| PCA | road_group | CNN-LSTM | 0.7958 | 0.0040 | 0.7836 | 0.0122 |
| PCA | road_group | Transformer | 0.7518 | 0.0054 | 0.7707 | -0.0189 |
| PCA | surface_type | Logistic Regression | 0.5528 | 0.0000 | 0.4491 | 0.1037 |
| PCA | surface_type | Random Forest | 0.5523 | 0.0022 | 0.5424 | 0.0099 |
| PCA | surface_type | MLP | 0.5717 | 0.0034 | 0.5679 | 0.0038 |
| PCA | surface_type | CNN 1D | 0.5931 | 0.0039 | 0.5821 | 0.0110 |
| PCA | surface_type | LSTM | 0.5701 | 0.0117 | 0.5724 | -0.0023 |
| PCA | surface_type | GRU | 0.5914 | 0.0030 | - | - |
| PCA | surface_type | CNN-LSTM | 0.5876 | 0.0004 | 0.5721 | 0.0155 |
| PCA | surface_type | Transformer | 0.5899 | 0.0036 | 0.5247 | 0.0651 |
| PCA | road_condition | Logistic Regression | 0.3339 | 0.0001 | 0.3336 | 0.0003 |
| PCA | road_condition | Random Forest | 0.4278 | 0.0023 | 0.3734 | 0.0544 |
| PCA | road_condition | MLP | 0.4375 | 0.0056 | 0.3700 | 0.0675 |
| PCA | road_condition | CNN 1D | 0.4377 | 0.0112 | 0.4237 | 0.0140 |
| PCA | road_condition | LSTM | 0.4477 | 0.0113 | 0.4350 | 0.0127 |
| PCA | road_condition | GRU | 0.4448 | 0.0085 | - | - |
| PCA | road_condition | CNN-LSTM | 0.4474 | 0.0055 | 0.4412 | 0.0061 |
| PCA | road_condition | Transformer | 0.4509 | 0.0091 | 0.4264 | 0.0245 |
| PCA | speed_compliance | Logistic Regression | 0.4212 | 0.0000 | 0.4151 | 0.0061 |
| PCA | speed_compliance | Random Forest | 0.5041 | 0.0030 | 0.4329 | 0.0713 |
| PCA | speed_compliance | MLP | 0.4992 | 0.0082 | 0.4614 | 0.0379 |
| PCA | speed_compliance | CNN 1D | 0.5374 | 0.0106 | 0.4898 | 0.0476 |
| PCA | speed_compliance | LSTM | 0.5553 | 0.0121 | 0.5038 | 0.0515 |
| PCA | speed_compliance | GRU | 0.5467 | 0.0091 | - | - |
| PCA | speed_compliance | CNN-LSTM | 0.5349 | 0.0045 | 0.5196 | 0.0152 |
| PCA | speed_compliance | Transformer | 0.5291 | 0.0179 | 0.4676 | 0.0615 |
| PCA | traffic_flow | Logistic Regression | 0.7820 | 0.0000 | 0.7840 | -0.0019 |
| PCA | traffic_flow | Random Forest | 0.7609 | 0.0010 | 0.7587 | 0.0022 |
| PCA | traffic_flow | MLP | 0.7915 | 0.0026 | 0.7755 | 0.0160 |
| PCA | traffic_flow | CNN 1D | 0.7917 | 0.0044 | 0.7936 | -0.0019 |
| PCA | traffic_flow | LSTM | 0.8039 | 0.0076 | 0.7984 | 0.0055 |
| PCA | traffic_flow | GRU | 0.8082 | 0.0045 | - | - |
| PCA | traffic_flow | CNN-LSTM | 0.8051 | 0.0035 | 0.8037 | 0.0014 |
| PCA | traffic_flow | Transformer | 0.8207 | 0.0083 | 0.8099 | 0.0108 |
| Sem PCA | road_group | Logistic Regression | 0.7015 | 0.0000 | 0.7010 | 0.0005 |
| Sem PCA | road_group | Random Forest | 0.7484 | 0.0007 | 0.7502 | -0.0018 |
| Sem PCA | road_group | MLP | 0.7122 | 0.0048 | 0.7156 | -0.0034 |
| Sem PCA | road_group | CNN 1D | 0.7862 | 0.0064 | 0.7525 | 0.0338 |
| Sem PCA | road_group | LSTM | 0.7820 | 0.0070 | 0.7868 | -0.0047 |
| Sem PCA | road_group | GRU | 0.8032 | 0.0035 | - | - |
| Sem PCA | road_group | CNN-LSTM | 0.8115 | 0.0036 | 0.7867 | 0.0249 |
| Sem PCA | road_group | Transformer | 0.7701 | 0.0051 | 0.7833 | -0.0132 |
| Sem PCA | surface_type | Logistic Regression | 0.5652 | 0.0000 | 0.4594 | 0.1058 |
| Sem PCA | surface_type | Random Forest | 0.5915 | 0.0026 | 0.5851 | 0.0064 |
| Sem PCA | surface_type | MLP | 0.5815 | 0.0036 | 0.5854 | -0.0039 |
| Sem PCA | surface_type | CNN 1D | 0.5860 | 0.0083 | 0.5770 | 0.0090 |
| Sem PCA | surface_type | LSTM | 0.5928 | 0.0074 | 0.5831 | 0.0097 |
| Sem PCA | surface_type | GRU | 0.5914 | 0.0040 | - | - |
| Sem PCA | surface_type | CNN-LSTM | 0.5791 | 0.0110 | 0.5882 | -0.0091 |
| Sem PCA | surface_type | Transformer | 0.6035 | 0.0032 | 0.5595 | 0.0440 |
| Sem PCA | road_condition | Logistic Regression | 0.3324 | 0.0001 | 0.3321 | 0.0003 |
| Sem PCA | road_condition | Random Forest | 0.4706 | 0.0015 | 0.4095 | 0.0611 |
| Sem PCA | road_condition | MLP | 0.4390 | 0.0043 | 0.3689 | 0.0701 |
| Sem PCA | road_condition | CNN 1D | 0.4568 | 0.0049 | 0.4287 | 0.0281 |
| Sem PCA | road_condition | LSTM | 0.4616 | 0.0052 | 0.4342 | 0.0274 |
| Sem PCA | road_condition | GRU | 0.4588 | 0.0031 | - | - |
| Sem PCA | road_condition | CNN-LSTM | 0.4643 | 0.0084 | 0.4295 | 0.0348 |
| Sem PCA | road_condition | Transformer | 0.4721 | 0.0031 | 0.4439 | 0.0282 |
| Sem PCA | speed_compliance | Logistic Regression | 0.4178 | 0.0000 | 0.4108 | 0.0070 |
| Sem PCA | speed_compliance | Random Forest | 0.6086 | 0.0033 | 0.5838 | 0.0248 |
| Sem PCA | speed_compliance | MLP | 0.5411 | 0.0206 | 0.4415 | 0.0997 |
| Sem PCA | speed_compliance | CNN 1D | 0.5264 | 0.0069 | 0.4718 | 0.0546 |
| Sem PCA | speed_compliance | LSTM | 0.5435 | 0.0143 | 0.5350 | 0.0085 |
| Sem PCA | speed_compliance | GRU | 0.5713 | 0.0089 | - | - |
| Sem PCA | speed_compliance | CNN-LSTM | 0.5470 | 0.0112 | 0.4939 | 0.0531 |
| Sem PCA | speed_compliance | Transformer | 0.5461 | 0.0089 | 0.4745 | 0.0716 |
| Sem PCA | traffic_flow | Logistic Regression | 0.7860 | 0.0000 | 0.7842 | 0.0018 |
| Sem PCA | traffic_flow | Random Forest | 0.8386 | 0.0009 | 0.8327 | 0.0059 |
| Sem PCA | traffic_flow | MLP | 0.7914 | 0.0035 | 0.7696 | 0.0217 |
| Sem PCA | traffic_flow | CNN 1D | 0.7970 | 0.0035 | 0.7975 | -0.0005 |
| Sem PCA | traffic_flow | LSTM | 0.8078 | 0.0027 | 0.8124 | -0.0047 |
| Sem PCA | traffic_flow | GRU | 0.8136 | 0.0029 | - | - |
| Sem PCA | traffic_flow | CNN-LSTM | 0.7909 | 0.0024 | 0.8053 | -0.0144 |
| Sem PCA | traffic_flow | Transformer | 0.8257 | 0.0031 | 0.8251 | 0.0006 |
