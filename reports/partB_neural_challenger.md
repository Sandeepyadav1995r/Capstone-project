# Part B — Neural Challenger Report (Stage 3)

- Generated (UTC): `2026-12-18T22:16:28+00:00`
- Device: `cpu` | Seed: `42` | Stage 2 Threshold: `0.11`
- Parameter count check: formula=`163905` (linear=`163713`, bn=`192`), actual=`163905` (equal)
- Best epoch: `3` (val PR-AUC=`0.2484`), early stopping triggered at epoch `11` (patience=8)
- Checkpoint reload max logit diff: `0.000e+00` (< 1e-6)
- ETA pipeline saved: `models/eta_pipeline.joblib` (MAE=`3.9071`, RMSE=`5.2706`, R²=`0.8731`)

## Test-Set Comparison (Stage 2 Threshold)
| Model | PR-AUC | Recall | Precision | Cost (INR / 1,000 orders) |
|---|---:|---:|---:|---:|
| Stage 2 Best (`cancel_pipeline.joblib`) | 0.2296 | 0.5096 | 0.2198 | 5625.00 |
| CancelMLP (`cancel_mlp.pt`) | 0.2111 | 1.0000 | 0.0656 | 13987.50 |

## Serving Recommendation
Serve the Stage 2 tree model (`cancel_pipeline.joblib`) at threshold `0.11`. On the test set it achieves PR-AUC `0.2296`, recall `0.5096`, precision `0.2198`, and cost INR `5625.00` per 1,000 orders versus CancelMLP's PR-AUC `0.2111`, recall `1.0000`, precision `0.0656`, and INR `13987.50` per 1,000 orders. Tree models handle tabular non-linearities reliably, support exact SHAP margin explanations for operations audits, and keep operating cost lower without neural-training overhead.

## Training Log (Per Epoch)
| Epoch | Train Loss | Val PR-AUC | LR |
|---:|---:|---:|---:|
| 1 | 1.35562 | 0.2033 | 0.001 |
| 2 | 1.03756 | 0.2382 | 0.001 |
| 3 | 0.82979 | 0.2484 | 0.001 |
| 4 | 0.60562 | 0.2221 | 0.001 |
| 5 | 0.41562 | 0.2212 | 0.001 |
| 6 | 0.28496 | 0.2060 | 0.001 |
| 7 | 0.20089 | 0.1784 | 0.001 |
| 8 | 0.14945 | 0.1819 | 0.0005 |
| 9 | 0.12307 | 0.1888 | 0.0005 |
| 10 | 0.10640 | 0.1949 | 0.0005 |
| 11 | 0.09236 | 0.1752 | 0.0005 |
