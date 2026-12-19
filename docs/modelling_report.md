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

## Decision threshold and cost

False positives cost 15 INR and false negatives cost 120 INR. The brief specifies this threshold comparison on the held-out test set, which limits its independence.

| threshold | TN | FP | FN | TP | precision | recall | F1 | cost INR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 657.0000 | 58.0000 | 45.0000 | 40.0000 | 0.4082 | 0.4706 | 0.4372 | 6270.0000 |
| 0.3000 | 700.0000 | 15.0000 | 60.0000 | 25.0000 | 0.6250 | 0.2941 | 0.4000 | 7425.0000 |
| 0.4000 | 713.0000 | 2.0000 | 65.0000 | 20.0000 | 0.9091 | 0.2353 | 0.3738 | 7830.0000 |
| 0.5000 | 715.0000 | 0.0000 | 69.0000 | 16.0000 | 1.0000 | 0.1882 | 0.3168 | 8280.0000 |

The cheapest threshold is 0.2.

## Fairness by city tier

| group | orders | positives | predicted risky share | recall | precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1057 | 0.4478 | 0.4478 |
| Tier-2 | 166 | 18 | 0.1867 | 0.5556 | 0.3226 |

Absolute gaps are predicted risky share 0.0811, recall 0.1078, precision 0.1252.

These gaps are indicative because Tier-2 has few positive test cases. The risk-share gap merits monitoring, the recall gap is concerning for missed refunds, and the precision gap is concerning for unnecessary reviews. None should be treated as conclusive with 18 Tier-2 positives. If gaps persist, evaluate group calibration and review thresholds with care staff while retaining human review.

## Regularization and interpretation

| penalty | solver | C | zero coefficients | zero features | test ROC AUC |
| --- | --- | --- | --- | --- | --- |
| l1 | liblinear | 1.0000 | 8 | numeric__delivery_distance_km, numeric__promised_eta_min, numeric__value_per_item, numeric__cuisine_category_North Indian, numeric__payment_mode_Card, numeric__payment_mode_Wallet, segment__segment_Frequent regulars, segment__segment_High-value customers | 0.7919 |
| l2 | liblinear | 1.0000 | 0 | none | 0.7905 |

Both logistic models use C=1 and liblinear, which supports L1. L1 can set coefficients exactly to zero, while L2 generally shrinks them.

Random forest out-of-bag accuracy is 0.9038.

### Top ten forest features

| feature | impurity importance | permutation AUC drop | permutation SD |
| --- | --- | --- | --- |
| numeric__delay_min | 0.2029 | 0.0433 | 0.0117 |
| numeric__delay_ratio | 0.1507 | 0.0385 | 0.0177 |
| numeric__actual_delivery_min | 0.1276 | 0.0104 | 0.0055 |
| numeric__restaurant_rating | 0.0536 | 0.0213 | 0.0113 |
| numeric__delivery_distance_km | 0.0448 | -0.0092 | 0.0035 |
| numeric__value_per_item | 0.0412 | 0.0013 | 0.0024 |
| numeric__customer_tenure_days | 0.0412 | 0.0041 | 0.0025 |
| numeric__avg_order_value_inr | 0.0399 | 0.0009 | 0.0071 |
| numeric__promised_eta_min | 0.0396 | -0.0048 | 0.0037 |
| numeric__order_value_inr | 0.0361 | 0.0001 | 0.0018 |

Impurity importance ranks features by reductions in tree impurity. Permutation importance measures the test ROC AUC drop after shuffling, and is reported for interpretation only.

Delay and delay ratio make business sense because late arrivals can prompt refund requests. Restaurant rating can also reflect a poor food experience, although correlated features can share importance.

Features with negligible or negative measured permutation drop (at most 0.002) are numeric__delivery_distance_km, numeric__value_per_item, numeric__avg_order_value_inr, numeric__promised_eta_min, numeric__order_value_inr. These show little independent predictive signal in this test sample.
