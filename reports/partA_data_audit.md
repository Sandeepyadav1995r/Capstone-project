
# Part A — Data Cleaning & Validation Audit

## Pipeline Overview
- **Raw data generator:** `data/generate_data.py` (`seed=2026`)
- **Cleaning module:** `src/cleaning.py` -> outputs saved to `data/cleaned/`
- **Validation module:** `src/validate_data.py`
- **Unified runner:** `scripts/partA_clean_audit.py`
- **Raw audit log:** `reports/partA_audit_raw.txt`

## Cleaned Dataset Summary

| File | Rows | Cols | Exact Duplicate Rows | Primary Key Check | Nulls by Column |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `anomaly_truth.csv` | 120 | 1 | 0 | — | None |
| `customers.csv` | 1,800 | 6 | 0 | `customer_id`: 0 nulls, 0 dupes | None |
| `interactions.csv` | 19,694 | 3 | 0 | Composite (`user_id`, `restaurant_id`, `rating`) | None |
| `orders.csv` | 12,000 | 16 | 0 | `order_id`: 0 nulls, 0 dupes | `distance_km`: 480, `prep_time_min`: 360, `rider_load`: 360, `weather`: 240 |
| `restaurants.csv` | 240 | 5 | 0 | `restaurant_id`: 0 nulls, 0 dupes | None |
| `tickets.csv` | 600 | 3 | 0 | `ticket_id`: 0 nulls, 0 dupes | None |
| `golden_set.json` | 16 items | — | — | List of dicts (`question`, `expected_doc_id`) | — |
| `help_center.json` | 18 items | — | — | List of dicts (`doc_id`, `text`) | — |

## Integrity & Quality Findings
- **Deduplication:** `orders.csv` raw generation contained 12,400 rows (400 duplicate rows, 12,000 unique `order_id`); cleaned output retains 12,000 unique orders with 0 exact duplicates.
- **Foreign-Key Integrity:**
  - `orders.csv.customer_id` -> `customers.csv.customer_id`: **0 orphan rows**
  - `orders.csv.restaurant_id` -> `restaurants.csv.restaurant_id`: **0 orphan rows**
- **Missing Values:** Intentional nulls remain in `orders.csv` (`distance_km`: 480, `prep_time_min`: 360, `rider_load`: 360, plus `weather`), to be handled via imputation during feature engineering/modeling rather than dropped blindly.
- **Schema Notes:**
  - `interactions.csv` uses `['user_id', 'restaurant_id', 'rating']` (no `interaction_id` or `customer_id`).
  - `tickets.csv` has no `customer_id` column.
- **Target Leakage Note:** `refund_issued` in `orders.csv` should be excluded or audited carefully before downstream modeling.
