# Customer Churn Prediction - PyTorch

**Business Problem:** Which customers will leave the company? If we know early, we can save them.

**Data:** 10,000 customers - Age, Tenure, Monthly Bill (SEK), Support Calls, Satisfaction, Contract, Num Services

**Model:** PyTorch MLP - 7 inputs -> 32 -> 16 -> 1 output (Leave? Yes/No), BCEWithLogitsLoss, Adam

## How to run
```
pip install -r requirements.txt
python churn_pytorch_fixed.py
```

## Results - The Important Story

**First version (before fix):**
- Accuracy 81.7% - looked good, but FAKE
- Recall 0% - model predicted NO churn at all, TP = 0
- Problem: Class Imbalance - 81.7% stay, 18.3% leave. Model learned to always say Stay.

**Fixed version (this repo):**
- Accuracy 70.9% - lower, but REAL
- Recall 43% - caught 236 churners out of 549
- Fix: pos_weight = 4.5 (punish missing churner 4.5x more) + threshold 0.5 -> 0.3

Lesson: High accuracy can be a lie if data is imbalanced.

## Graphs

### Confusion Matrix - Fixed
[Confusion](churn_confusion.png)

### What Makes Customers Leave?
[Feature Importance](churn_feature_importance.png)

### Training Loss
[Loss](churn_loss.png)
