# Modelling report

## Customer segmentation

| K | inertia | silhouette |
| --- | --- | --- |
| 2.0000 | 1473.6338 | 0.5337 |
| 3.0000 | 465.9061 | 0.7000 |
| 4.0000 | 362.4480 | 0.5825 |
| 5.0000 | 305.2331 | 0.5777 |
| 6.0000 | 260.3505 | 0.4919 |

K=3 has the highest silhouette score. Inertia decreases as more clusters are added, so silhouette helps balance separation and compactness. Segment names describe the observed order frequency and average value.

### Segment profiles

| segment | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | refund_rate |
| --- | --- | --- | --- | --- | --- |
| Frequent regulars | 412 | 14.0049 | 278.5850 | 704.5728 | 0.0990 |
| High-value customers | 270 | 5.1222 | 740.0037 | 510.9926 | 0.1278 |
| Occasional customers | 366 | 2.2213 | 325.9481 | 60.9863 | 0.1141 |
