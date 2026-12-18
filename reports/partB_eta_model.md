# Part B — ETA Model Report

- Generated (UTC): `2026-12-18T21:11:52+00:00`
- Target: `delivery_time_min`
- Excluded leakage/ID cols: `['cancelled', 'customer_id', 'delivery_time_min', 'order_id', 'refund_issued', 'restaurant_id']`
- Train / Test rows: `9600` / `2400`
- Best model (by Test MAE): **`hist_gbr`**

| Model | Train MAE | Train RMSE | Train R2 | Test MAE | Test RMSE | Test R2 |
|---|---:|---:|---:|---:|---:|---:|
| hist_gbr | 3.110 | 4.166 | 0.918 | 3.913 | 5.285 | 0.872 |
| random_forest | 1.514 | 2.023 | 0.981 | 4.214 | 5.665 | 0.853 |
| ridge | 3.555 | 4.710 | 0.895 | 4.387 | 5.810 | 0.846 |
