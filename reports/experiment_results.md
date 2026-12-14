# Experiment Results (auto-generated)

Generated: 2026-12-14 20:31:38  
Source: `python -m experiments.run_experiments`

## Summary

- Total experiments: 15
- Successful: 15
- Failed: 0
- Hold-out test set: 20000 ratings (test_size=0.2, random_state=42)
- Cross-validation: 5-fold, same folds for every run

## Results

| Rank | Model | Parameters | RMSE | MAE | CV RMSE (mean ± std) | Train time (s) | MLflow run |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | svd | n_factors=100, n_epochs=30, lr_all=0.01, reg_all=0.1 | 0.9126 | 0.7213 | 0.9119 ± 0.0037 | 0.99 | `30714b90` |
| 2 | knn_baseline | k=40, sim=pearson_baseline, user_based=False | 0.9169 | 0.7188 | 0.9155 ± 0.0038 | 0.93 | `fe4e798f` |
| 3 | svd | n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.05 | 0.9296 | 0.7348 | 0.9298 ± 0.0033 | 0.66 | `e75689c0` |
| 4 | svd | n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02 | 0.9348 | 0.7377 | 0.9338 ± 0.0038 | 0.29 | `6949f6f3` |
| 5 | svd | n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02 | 0.9352 | 0.7375 | 0.9350 ± 0.0036 | 0.69 | `bb720a36` |
| 6 | baseline | - | 0.9442 | 0.7490 | 0.9436 ± 0.0037 | 0.06 | `2de13f29` |
| 7 | nmf | n_factors=15, n_epochs=50 | 0.9594 | 0.7533 | 0.9623 ± 0.0025 | 1.12 | `da022b78` |
| 8 | svd | n_factors=150, n_epochs=30, lr_all=0.01, reg_all=0.02 | 0.9596 | 0.7535 | 0.9599 ± 0.0044 | 1.11 | `f0d67070` |
| 9 | svd | n_factors=100, n_epochs=50, lr_all=0.005, reg_all=0.02 | 0.9667 | 0.7583 | 0.9648 ± 0.0046 | 1.44 | `240387d8` |
| 10 | knn | k=40, sim=msd, user_based=False | 0.9726 | 0.7681 | 0.9733 ± 0.0033 | 0.31 | `9d0a35a1` |
| 11 | knn | k=40, sim=pearson, user_based=True | 1.0150 | 0.8037 | 1.0120 ± 0.0044 | 0.50 | `a7a4930b` |
| 12 | knn | k=40, sim=cosine, user_based=True | 1.0194 | 0.8038 | 1.0171 ± 0.0047 | 0.42 | `207036cf` |
| 13 | knn | k=20, sim=cosine, user_based=True | 1.0284 | 0.8099 | 1.0252 ± 0.0037 | 0.40 | `67c5d12b` |
| 14 | nmf | n_factors=50, n_epochs=50 | 1.0294 | 0.7851 | 1.0313 ± 0.0047 | 1.78 | `08bd60b5` |
| 15 | nmf | n_factors=100, n_epochs=50 | 1.1017 | 0.8394 | 1.1020 ± 0.0047 | 2.48 | `8aa1e764` |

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
- CV RMSE: 0.9119 ± 0.0037
- Run ID: `30714b909ff34d24ad6b593ac13e60c6`

## Recommendation

Register `svd_n_factors=100_n_epochs=30_lr_all=0.01_reg_all=0.1` as the Production model (`movie-rating-model`).
