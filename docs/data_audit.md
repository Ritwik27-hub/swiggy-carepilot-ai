# Data audit

Raw shape: 4080 rows, 21 columns.

Exact duplicate rows beyond first occurrences: 80.

## Column types and missing values

| column | dtype | missing |
| --- | --- | --- |
| order_id | object | 0 |
| customer_id | object | 0 |
| order_date | object | 0 |
| order_hour | int64 | 0 |
| city | object | 0 |
| city_tier | object | 0 |
| cuisine_category | object | 0 |
| membership_level | object | 0 |
| payment_mode | object | 0 |
| weather | object | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

## Numeric summary

| statistic | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 3911.0000 | 3885.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 |
| mean | 17.2833 | 3.5892 | 397.3439 | 4.1320 | 36.5123 | 50.9583 | 4.0840 | 40.7977 | 557.5735 | 10.9130 | 370.7203 | 0.1069 |
| std | 3.7804 | 1.5836 | 370.3997 | 2.3687 | 9.9172 | 18.8397 | 0.4919 | 13.8887 | 293.4215 | 5.7751 | 184.1743 | 0.3090 |
| min | 10.0000 | 1.0000 | 95.0000 | 0.4000 | 15.0000 | 13.0000 | 2.5000 | 18.0000 | 3.0000 | 1.0000 | 156.0000 | 0.0000 |
| 25% | 14.0000 | 2.0000 | 244.7500 | 2.4000 | 29.0000 | 39.0000 | 3.7000 | 28.0000 | 417.7500 | 5.0000 | 262.0000 | 0.0000 |
| 50% | 18.0000 | 3.0000 | 312.0000 | 3.7000 | 35.0000 | 49.0000 | 4.1000 | 41.0000 | 588.0000 | 13.0000 | 298.5000 | 0.0000 |
| 75% | 20.0000 | 5.0000 | 430.0000 | 5.4000 | 42.0000 | 59.0000 | 4.4000 | 53.0000 | 755.0000 | 15.0000 | 355.0000 | 0.0000 |
| max | 23.0000 | 9.0000 | 8874.0000 | 14.0000 | 80.0000 | 290.0000 | 5.0000 | 65.0000 | 1309.0000 | 22.0000 | 963.0000 | 1.0000 |

## Cleaning decisions

Exact duplicates are removed, keeping the first occurrence. Dates are parsed using DD-MM-YYYY.

Missing restaurant ratings and ages are filled with their respective medians (4.1 and 41.0). The median is robust to extreme values and preserves the typical rating and age.

The IQR rule flags 410 orders outside -31.00 to 705.00 INR. Flagged orders are retained because genuine large orders can be valuable and deleting them would change the population. The flag can also include ordinary orders above the statistical cutoff.

Cleaning statistics use all rows as specified in the brief. This can leak information from the test split. In production, fit imputation and flag thresholds on training data only.

## Feature choices

Distance bands use (-infinity, 3], (3, 7], (7, 10] and (10, infinity) km. Open-ended outer bands cover every observed distance.

Membership uses Basic = 0, Silver = 1 and Gold = 2. Alphabetical encoding would put Gold before Silver. That would misrepresent the increasing membership levels.

Nominal categories are one-hot encoded. Scaling is deferred to the modelling pipeline so that its parameters are fitted on training data only. Cleaning and segmentation still use all rows as a simplification of this exercise.
