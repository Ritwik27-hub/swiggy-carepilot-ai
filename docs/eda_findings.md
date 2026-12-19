# Exploratory findings

Population: 4,000 deduplicated, imputed orders.

## Five-number summaries

| statistic | order_value_inr | delivery_distance_km | actual_delivery_min | restaurant_rating |
| --- | --- | --- | --- | --- |
| min | 95.0000 | 0.4000 | 13.0000 | 2.5000 |
| 25% | 245.0000 | 2.4000 | 39.0000 | 3.8000 |
| 50% | 311.0000 | 3.7000 | 49.0000 | 4.1000 |
| 75% | 429.0000 | 5.4000 | 59.0000 | 4.4000 |
| max | 8874.0000 | 14.0000 | 290.0000 | 5.0000 |

The most skewed column by absolute sample skewness is order_value_inr (12.5939). Its long tail makes the distribution asymmetric.

## 1.5 × IQR outliers

| column | lower fence | upper fence | outliers |
| --- | --- | --- | --- |
| order_value_inr | -31.0000 | 705.0000 | 410 |
| delivery_distance_km | -2.1000 | 9.9000 | 105 |
| actual_delivery_min | 9.0000 | 89.0000 | 105 |
| restaurant_rating | 2.9000 | 5.3000 | 23 |

## Numeric correlations with refund_requested

| column | correlation |
| --- | --- |
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.1200 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0072 |
| order_value_inr | 0.0032 |

## Refund rate by city_tier

| city_tier | orders | refunds | refund_percent |
| --- | --- | --- | --- |
| Metro | 3183 | 320 | 10.0534 |
| Tier-2 | 817 | 107 | 13.0967 |

## Refund rate by payment_mode

| payment_mode | orders | refunds | refund_percent |
| --- | --- | --- | --- |
| Card | 743 | 80 | 10.7672 |
| Cash on Delivery | 694 | 84 | 12.1037 |
| UPI | 2157 | 217 | 10.0603 |
| Wallet | 406 | 46 | 11.3300 |

## Refund rate by weather

| weather | orders | refunds | refund_percent |
| --- | --- | --- | --- |
| Clear | 3230 | 314 | 9.7214 |
| Rain | 770 | 113 | 14.6753 |
