# Error Overlap in Human-AI Complementarity

Across three binary classification tasks (Heart Disease, German Credit, Breast Cancer), model-human error overlap predicts human-AI team accuracy better than standalone model accuracy. On Heart Disease, the least accurate model in the pool (Gradient Boosting, 80.8%) forms the strongest team under learned deferral (84.9%), beating the most accurate model's team (Logistic L1, 82.5%) by 2.36 percentage points. Error overlap is negatively correlated with oracle team gain: r = −0.86 on Heart Disease, ρ = −0.60 on German Credit.

**The "human" is simulated.** Each dataset's expert is a logistic regression (C=0.3) fit on a small, domain-plausible feature subset with Gaussian noise (σ=0.08) added to its predicted probabilities, following standard practice in the learning-to-defer literature. The feature subsets are:

- **Heart Disease** (cardiologist): age, chest pain type, exercise-induced angina, ST depression, number of major vessels
- **German Credit** (loan officer): duration, amount, employment length, age, housing
- **Breast Cancer** (pathologist): mean radius, mean texture, mean smoothness, mean compactness, worst radius

The point is structural — the human uses fewer features and a simpler decision boundary, so its error pattern differs from the richer models in predictable ways.

## What's measured

- **Error overlap** — fraction of total errors shared between model and human (Jaccard on error sets). Range: 0 (completely different errors) to 1 (identical errors).
- **Oracle accuracy** — accuracy when an oracle always picks whichever agent is correct. Upper bound on any deferral policy.
- **Complementarity gap** — reduction in error rate achievable by optimal routing vs. the better individual agent.
- **Human advantage** — fraction of model errors where the human is correct.
- **Model advantage** — fraction of human errors where the model is correct.

## Deferral strategies

- **Confidence thresholding** — model handles inputs where max p̂(y|x) ≥ τ; the rest go to the human. Sweep τ, report best team accuracy.
- **Learned deferral** — augment the label space with a deferral class ⊥, train on cross-validated model errors and human correctness. Asks "is the human better here?" rather than "is the model uncertain?"
- **Oracle deferral** — always pick whichever agent is correct. Not achievable, but bounds what is possible.

## Fairness: deferral rates across groups

The German Credit dataset includes a `foreign_worker` attribute (96% foreign, 4% non-foreign). Deferral policies allocate human review differently across groups, independent of their accuracy effect:

Under **confidence thresholding**, foreign workers are deferred at higher rates (e.g. Logistic L2: 12.0% foreign vs. 0.0% non-foreign), because the model is less confident on the majority group. Under **learned deferral**, the pattern reverses: non-foreign workers are deferred more (e.g. Gradient Boosting: 15.8% non-foreign vs. 5.1% foreign), because the human expert is more accurate on that subgroup and learned deferral correctly identifies this.

The largest disparities are:

| Model | Threshold gap | Learned gap |
|---|---|---|
| Logistic (L2) | −12.0 pp | +2.7 pp |
| Gradient Boosting | −2.8 pp | +10.8 pp |
| Random Forest | −5.1 pp | +8.9 pp |

(Gap = non-foreign rate minus foreign rate. Negative means foreign workers deferred more.)

## How to run

```bash
pip install -r requirements.txt
python experiment.py --dataset heart --n-splits 3   # fast smoke run (~30s)
python experiment.py                                 # full run (~5 min)
python experiment.py --refresh-data                  # re-download UCI datasets
```

The full run produces `results.csv`, `significance_tests.txt`, `fairness_analysis.txt`, and `fig1.png` through `fig4.png`.

## Statistical notes

All results use 10-fold stratified cross-validation (seed=42) with isotonic calibration. Training-side deferral features use `cross_val_predict` (3-fold inner CV) to avoid leakage — the model never sees its own training-set probabilities when learning to defer. Paired t-tests comparing best-by-accuracy vs. best-by-team models apply the Nadeau–Bengio correction, which inflates variance to account for the non-independence of overlapping CV folds. The rank flips are directionally consistent but not statistically significant at conventional levels (Heart Disease: p = 0.28; German Credit: p = 0.24, both Nadeau–Bengio corrected), a consequence of small test folds (~30 samples on Heart Disease).

## Limitations

- The human expert is simulated, not a real clinician or loan officer.
- All three datasets are small (297–1000 samples) and tabular; generalization to larger or non-tabular settings is untested.
- The learned deferral classifier is always logistic regression; a richer model could amplify the complementarity effect.
- The human is treated as fixed, but in practice routing changes future human capability through skill atrophy and over-reliance.

## License

MIT
