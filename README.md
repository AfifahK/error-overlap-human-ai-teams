# Error Overlap in Human-AI Complementarity

When you pick a model to deploy alongside a human decision-maker, you usually pick the most accurate one. This experiment shows that's not always the right call. What matters more is *where* the model fails relative to the human — error overlap predicts team accuracy better than standalone accuracy does.

Across three classification tasks, error overlap between model and human correlates negatively with team gain under oracle deferral (r = −0.86 on Heart Disease, ρ = −0.60 on German Credit). On Heart Disease, the least accurate model in the pool (Gradient Boosting, 80.8%) forms the best team under learned deferral (84.9%), beating the most accurate model's team by 2.36 pp — though this isn't significant at conventional levels (p = 0.28, Nadeau–Bengio corrected) given ~30-sample test folds. The deferral strategy also changes *who gets human review*: on German Credit, confidence thresholding sends foreign workers to the human more often, while learned deferral flips the pattern entirely.

**The human expert is simulated** — a logistic regression (C=0.3) on a restricted feature subset with Gaussian noise (σ=0.08) on its probabilities, standard in the learning-to-defer literature. The "cardiologist" sees age, chest pain type, exercise-induced angina, ST depression, and number of major vessels. The "loan officer" sees duration, amount, employment length, age, and housing. The "pathologist" sees mean radius, texture, smoothness, compactness, and worst radius. These aren't realistic clinicians. The point is structural — fewer features and a simpler boundary produce error patterns that differ from richer models in predictable ways.

## What's measured

- **Error overlap** — Jaccard index on error sets. 0 = completely different errors, 1 = identical.
- **Oracle accuracy** — always picks whichever agent is right. Upper bound on any deferral policy.
- **Complementarity gap** — how much of the weaker agent's error rate the team can recover.
- **Human/model advantage** — fraction of one agent's errors where the other is correct.

## Deferral strategies

- **Confidence thresholding** — model handles inputs where max p̂(y|x) ≥ τ, rest go to human. Sweep τ, report best.
- **Learned deferral** — augment label space with a defer class ⊥, train on cross-validated model errors. Asks "is the human better here?" not "is the model uncertain?"
- **Oracle** — always right, not achievable, but bounds what's possible.

## Fairness

On German Credit (96% foreign workers, 4% non-foreign), deferral allocates human review unevenly across groups regardless of accuracy:

| Model | Threshold gap | Learned gap |
|---|---|---|
| Logistic L2 | −12.0 pp | +2.7 pp |
| Gradient Boosting | −2.8 pp | +10.8 pp |
| Random Forest | −5.1 pp | +8.9 pp |

(Gap = non-foreign minus foreign deferral rate. Negative = foreign workers deferred more.)

Under thresholding, the model is less confident on foreign workers so they get deferred more. Under learned deferral, the human is more accurate on the minority group, so non-foreign workers get deferred instead. The routing strategy doesn't just change team accuracy — it changes who experiences human review.

## How to run

```bash
pip install -r requirements.txt
python experiment.py --dataset breast --n-splits 3   # offline smoke run (~15s)
python experiment.py                                  # full run (~5 min)
python experiment.py --refresh-data                   # force re-download from UCI
```

First run on Heart Disease or German Credit needs network to fetch data from UCI; cached in `data/` after that. Breast Cancer ships with sklearn, works offline.

## Repository structure

```
experiment.py          # entrypoint — CV loops, CLI, reporting
src/
  datasets.py          # data loading and caching
  models.py            # simulated human + model zoo
  metrics.py           # error overlap, oracle accuracy, complementarity gap
  deferral.py          # confidence thresholding + learned deferral
  significance.py      # significance tests (Wilcoxon, Nadeau–Bengio)
  plotting.py          # fig1–fig4
data/                  # cached UCI datasets (gitignored, downloaded on first run)
  README.md            # source URLs, access date, licensing
outputs/               # committed results
  results.csv          # per-fold metrics for all models × datasets
  significance_tests.txt
  fairness_analysis.txt
  fig1.png–fig4.png
```

## Statistical notes

10-fold stratified CV (seed=42), isotonic calibration. Training-side deferral features use `cross_val_predict` (3-fold inner CV) to avoid leakage. Pairwise comparisons use Wilcoxon signed-rank tests and Nadeau–Bengio corrected paired t-tests — the correction inflates variance for the non-independence of CV folds. The rank flips are directionally consistent across Heart Disease and German Credit but not significant (p = 0.28, p = 0.24 respectively), which is expected with ~30-sample test folds.

## Limitations

- The human is simulated, not a real clinician or officer.
- Three small tabular datasets (297–1000 samples). Whether this holds on larger or non-tabular data is an open question.
- Learned deferral always uses logistic regression — a richer model might amplify the effect.
- The human is treated as fixed. In practice, routing changes human capability over time through skill atrophy and over-reliance.

## License

MIT
