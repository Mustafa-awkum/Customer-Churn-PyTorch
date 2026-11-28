# Customer Churn Prediction — PyTorch

> **For Swedish Companies:** Predict which customers will leave, so company can save them before they leave. Retaining a customer is cheaper than finding a new one.

## Business Impact
- **Telecom / SaaS / Banking (Telia, Spotify, Klarna):** Identify at-risk customers early.
- **Action:** Offer discount / support call to at-risk customers before churn.
- **Result:** Even small improvement in retention = large revenue saved.

## What I Found — The Real Lesson
First model looked good but was useless:
- Accuracy: **81.7%** — looks great
- Recall: **0%** — it predicted NOBODY would churn!

**Problem:** Class imbalance — most customers stay, few leave. Model learned to always say "will stay".

**Fix:**
- `pos_weight = 4.5` in loss function
- Decision threshold `0.5 → 0.3`

**After Fix:**
- Recall: **0% → 43%** — now model actually finds churners
- Accuracy drops slightly, but business value goes UP — because finding churners matters more than overall accuracy.

This is what real Data Science work looks like: not just accuracy, but understanding business cost.

## Tech Stack
Python • PyTorch • NumPy • Pandas • Matplotlib • Scikit-learn

## How to Run
```bash
pip install -r requirements.txt
python churn_pytorch_fixed.py
```

## Author
**Mustafa Kamal** — MPhil Applied Mathematics
[GitHub](https://github.com/Mustafa-awkum) | [LinkedIn](https://www.linkedin.com/in/mustafa-kamal-8b5a7124a/) | mustafa113226@gmail.com
