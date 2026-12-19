# Model registry

| version | file | training data | model | key parameters | test ROC AUC | test F1 | date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% split, seed 42) | XGBClassifier | n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9 | 0.7635 | 0.3238 | 2026-12-19 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% split, seed 42) | XGBClassifier | n_estimators=80, max_depth=2, learning_rate=0.05, subsample=1.0, colsample_bytree=None | 0.7965 | 0.3168 | 2026-12-19 |
