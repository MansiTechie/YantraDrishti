# Day 5 — Isolation Forest Anomaly Detection

## Objective
Unsupervised anomaly detection using NASA C-MAPSS FD001.

## Dataset
- Training rows: 16561
- Validation rows: 4070
- Training engines: 80
- Validation engines: 20
- Features: 46
- Test data used: No

## Model Configuration
- Model: Isolation Forest
- Estimators: 200
- Contamination: 0.05
- Random state: 42
- Training time: 0.5208 seconds

## Anomaly Scoring
- Score: Negative Isolation Forest decision function
- Higher score means more anomalous
- Threshold: 0.00000000
- Threshold method: 95th percentile of training scores

## Training Results
- Flagged anomalies: 828
- Flagged percentage: 4.9997%

## Validation Results
- Flagged anomalies: 208
- Flagged percentage: 5.1106%

## Inference
The reusable predict_anomaly() interface validates the 46-feature order and rejects missing or non-finite values.

## Limitations
- No ground-truth anomaly labels are available.
- Precision, recall, and F1-score are not calculated.
- Scores are not calibrated probabilities.
- Flagged anomalies are not confirmed failures.

## Model Artifact
ml/models/anomaly_isolation_forest.joblib
