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

## Refund prediction baselines

Stratified 80/20 split, seed 42.

| split | no refund | refund |
| --- | --- | --- |
| train | 2858 | 342 |
| test | 715 | 85 |

Always predicting no refund gives test accuracy 0.8938. Most orders have no refund, so accuracy alone hides missed refunds. Precision, recall, F1 and ROC AUC describe performance more fully.

### Test metrics and five-fold cross-validation

| model | accuracy | precision | recall | F1 | ROC AUC | train CV AUC | CV AUC | CV SD | train-CV gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.9137 | 0.9000 | 0.2118 | 0.3429 | 0.7903 | 0.7889 | 0.7640 | 0.0246 | 0.0249 |
| Random forest | 0.9113 | 0.8889 | 0.1882 | 0.3107 | 0.7401 | 0.9997 | 0.7440 | 0.0223 | 0.2558 |
| XGBoost | 0.9113 | 0.8500 | 0.2000 | 0.3238 | 0.7635 | 0.9064 | 0.7648 | 0.0262 | 0.1416 |

### Logistic regression confusion matrix

| actual | predicted 0 | predicted 1 |
| --- | --- | --- |
| 0 | 713 | 2 |
| 1 | 67 | 18 |

The mean training versus validation AUC gaps are Logistic regression 0.0249, Random forest 0.2558, XGBoost 0.1416. The larger forest and boosting gaps suggest more overfitting than the logistic baseline.

The untuned baseline with the highest training cross-validation AUC is XGBoost. The train-CV gap measures potential overfitting, with larger positive gaps suggesting it.

## Model tuning

ROC AUC was used for five-fold training cross-validation because it measures ranking across thresholds on an imbalanced target.

| model | combinations | best parameters | CV ROC AUC | accuracy | precision | recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random forest | 9 | {'model__max_depth': 8, 'model__min_samples_leaf': 2} | 0.7599 | 0.9125 | 0.9412 | 0.1882 | 0.3137 | 0.7695 |
| XGBoost | 6 | {'model__subsample': 1.0, 'model__n_estimators': 80, 'model__max_depth': 2, 'model__learning_rate': 0.05} | 0.7757 | 0.9137 | 1.0000 | 0.1882 | 0.3168 | 0.7965 |

The untuned baseline CV AUC is 0.7648. The champion is XGBoost, selected by training CV AUC alone. Test metrics are for reporting.
