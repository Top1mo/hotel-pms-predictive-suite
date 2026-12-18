## PCA and LDA experiments

We tested whether fewer input dimensions could preserve prediction quality for room rates (ADR) and cancellations (IsCanceled). We kept Ridge at alpha = 1 and logistic regression at C = 1 with a 0.5 decision threshold. Each comparison used 31,965 training bookings and 10,689 validation bookings. These are validation results. The experiment never loaded the final test partition.

### Method

We used the same grouped splits and task-specific preprocessing in every run. We excluded both targets from the predictors. Each pipeline fitted imputation, numeric scaling and categorical encoding on the training rows. One-hot indicators kept their original scale. Classification also used the team's log transformation for skewed features. We fitted the reduction step after preprocessing and applied the fitted pipeline unchanged to validation bookings.

Before scoring, we chose a 95% training variance threshold to limit discarded variation to 5% while reducing the number of inputs. We used centered PCA with full SVD separately for each task because the prepared inputs differ. For ADR, 28 components explained 94.68% and 29 explained 95.05%. For cancellation, 29 explained 94.79% and 30 explained 95.14%. These were the smallest counts that met our threshold.

LDA uses the training labels to find a direction that separates classes relative to variation within each class. With two cancellation classes, LDA can return at most one discriminant. We used that coordinate as the input to the same logistic regression classifier.

### ADR prediction

| Ridge input | Dimensions | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Original | 152 | 16.89 | 24.40 | 0.660 |
| PCA | 29 | 20.54 | 29.32 | 0.509 |

PCA removed 123 dimensions but increased RMSE by 4.91 ADR units, using unrounded scores. We recommend retaining the original Ridge features. PCA ranks directions by input variance without using ADR, so even a low-variance direction can carry useful pricing information.

### Cancellation prediction

| Logistic regression input | Dimensions | Accuracy | Precision | Recall | F1 | ROC AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 154 | 0.7530 | 0.6213 | 0.4146 | 0.4973 | 0.8000 | 0.6003 |
| PCA | 30 | 0.7318 | 0.5712 | 0.3603 | 0.4419 | 0.7809 | 0.5529 |
| LDA | 1 | 0.7519 | 0.6188 | 0.4117 | 0.4945 | 0.7975 | 0.5949 |

Of 3,150 actual cancellations, the original classifier identified 1,306, PCA identified 1,135 and LDA identified 1,297. LDA missed only nine more cancellations than the original model. We recommend the original features for the highest observed F1 and average precision. LDA is a compact alternative if a one-dimensional representation is useful. All three pipelines still require the original booking inputs.

### Reproduction

From the repository root with the project dependencies installed, run the following commands.

```sh
python src/data/download.py
python main.py prepare
python -m pytest -q tests/test_pca_comparison.py
python -m src.evaluation.pca_comparison
```

The CSV files in `outputs/pca/` contain validation scores, confusion counts and per-component variance fractions. The five fitted pipelines are saved under `artifacts/comparison_*.joblib` for local use. Exclude them from the submission ZIP. Each pipeline was reloaded and checked against predictions for ten validation rows.
