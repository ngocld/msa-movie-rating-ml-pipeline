# Experiment Results (auto-generated)

Generated: 2026-12-19 14:52:30  
Source: `python -m experiments.run_experiments`

## Summary

- Total experiments: 15
- Successful: 15
- Failed: 0
- Hold-out test set: 20000 ratings (test_size=0.2, random_state=42)
- Cross-validation: 5-fold on the training split only (hold-out never used), same folds for every run
- Train RMSE: error on the training split itself; Gap = hold-out RMSE - train RMSE (large gap: overfitting, high train RMSE: underfitting)

## Results

| Rank | Model | Parameters | RMSE | MAE | CV RMSE (mean ± std) | Train RMSE | Gap | Train time (s) | MLflow run |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | svd | n_factors=100, n_epochs=30, lr_all=0.01, reg_all=0.1 | 0.9126 | 0.7213 | 0.9240 ± 0.0053 | 0.7282 | +0.1844 | 1.09 | `01c6bae7` |
| 2 | knn_baseline | k=40, sim=pearson_baseline, user_based=False | 0.9169 | 0.7188 | 0.9307 ± 0.0062 | 0.4241 | +0.4928 | 0.92 | `ce0ba80b` |
| 3 | svd | n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.05 | 0.9296 | 0.7348 | 0.9426 ± 0.0056 | 0.7737 | +0.1559 | 0.80 | `7d953b49` |
| 4 | svd | n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02 | 0.9348 | 0.7377 | 0.9467 ± 0.0061 | 0.7754 | +0.1593 | 0.26 | `1e1a1e76` |
| 5 | svd | n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02 | 0.9352 | 0.7375 | 0.9476 ± 0.0052 | 0.6821 | +0.2531 | 0.54 | `82785823` |
| 6 | baseline | - | 0.9442 | 0.7490 | 0.9488 ± 0.0060 | 0.9232 | +0.0210 | 0.06 | `0bedafb8` |
| 7 | nmf | n_factors=15, n_epochs=50 | 0.9594 | 0.7533 | 0.9815 ± 0.0048 | 0.7943 | +0.1651 | 1.59 | `40662d96` |
| 8 | svd | n_factors=150, n_epochs=30, lr_all=0.01, reg_all=0.02 | 0.9596 | 0.7535 | 0.9756 ± 0.0047 | 0.2453 | +0.7143 | 1.30 | `633165df` |
| 9 | svd | n_factors=100, n_epochs=50, lr_all=0.005, reg_all=0.02 | 0.9667 | 0.7583 | 0.9737 ± 0.0052 | 0.3538 | +0.6129 | 1.60 | `71a0ab3f` |
| 10 | knn | k=40, sim=msd, user_based=False | 0.9726 | 0.7681 | 0.9893 ± 0.0073 | 0.7030 | +0.2696 | 0.40 | `b7d3a77e` |
| 11 | knn | k=40, sim=pearson, user_based=True | 1.0150 | 0.8037 | 1.0216 ± 0.0037 | 0.7553 | +0.2598 | 0.61 | `08cb2a2b` |
| 12 | knn | k=40, sim=cosine, user_based=True | 1.0194 | 0.8038 | 1.0221 ± 0.0041 | 0.8957 | +0.1236 | 0.58 | `e537b52d` |
| 13 | knn | k=20, sim=cosine, user_based=True | 1.0284 | 0.8099 | 1.0302 ± 0.0044 | 0.8465 | +0.1819 | 0.51 | `530b80b7` |
| 14 | nmf | n_factors=50, n_epochs=50 | 1.0294 | 0.7851 | 1.0334 ± 0.0099 | 0.8315 | +0.1979 | 2.13 | `2f9bed30` |
| 15 | nmf | n_factors=100, n_epochs=50 | 1.1017 | 0.8394 | 1.0981 ± 0.0114 | 0.9237 | +0.1780 | 2.96 | `5f18440e` |

## Best configuration per model family

| Family | Best run | RMSE | MAE | vs baseline |
|---|---|---:|---:|---:|
| SVD | `svd_n_factors=100_n_epochs=30_lr_all=0.01_reg_all=0.1` | 0.9126 | 0.7213 | +3.35% |
| KNN | `knn_baseline_k=40_sim=pearson_baseline_user_based=False` | 0.9169 | 0.7188 | +2.89% |
| Baseline | `baseline` | 0.9442 | 0.7490 | +0.00% |
| NMF | `nmf_n_factors=15_n_epochs=50` | 0.9594 | 0.7533 | -1.61% |

## Charts

![rmse_by_experiment](figures/rmse_by_experiment.png)

![rmse_vs_cost](figures/rmse_vs_cost.png)

## Best Model

- Run name: `svd_n_factors=100_n_epochs=30_lr_all=0.01_reg_all=0.1`
- Configuration: `{"model_type": "svd", "n_factors": 100, "n_epochs": 30, "lr_all": 0.01, "reg_all": 0.1}`
- RMSE: 0.9126
- MAE: 0.7213
- CV RMSE: 0.9240 ± 0.0053
- Run ID: `01c6bae7480d4f5d95a351326ca19597`

## Recommendation

Register `svd_n_factors=100_n_epochs=30_lr_all=0.01_reg_all=0.1` as the Production model (`movie-rating-model`).

Note: the runner-up `knn_baseline_k=40_sim=pearson_baseline_user_based=False` is only 0.0044 RMSE behind, which is less than one CV standard deviation (0.0053); prefer the cheaper of the two if training cost matters.
