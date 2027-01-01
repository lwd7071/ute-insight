# UTE Insight V6: Public Train/Validation

- Same 1,241 real Train posts / 5,624 real Train comments, 266 Validation posts / 1,205 comments, and 273/2,650 distinct synthetic Train-only rows.
- V6 audited topic, sentiment, spam and comment-role labels, plus sentiment eligibility, taken from the same frozen real cohorts used by the private V6 six-model runs. Pseudonyms, split/CV manifests, synthetic pool, and the already privacy-projected public V5 text are unchanged. No new original Facebook text is included.
- This public text projection is **not** the private V6 model input. Do not expect identical metrics. Private V6 aggregate results are in [team_v6_20270101](../../../reports/team_v6_20270101/README.md).
- Fit-only sentiment filtering and synthetic augmentation; same group folds and dose order. The separate [Test release](../v6-public-20270101-test/README.md) is evaluation only. Never fit or tune using it.
- `release.json` stores all CSV checksums and label distributions. Historical V5 source and holdout safeguards remain documented in the original public releases.

## Train with the public projection

```powershell
python -m pip install -r requirements-data.txt
python -m ml.training.public_v5 --dataset data/releases/v6-public-20270101 --model naive_bayes --task post_sentiment --mode cv --feature tfidf_hybrid
```

After selecting a configuration by grouped Train CV, run `--mode validation` on the same dataset. The existing adapter supports both V5 and V6 without loading Test. Choose any registered model/task with its feature, variant, context and parameter options; report these public runs separately from private V6 results.
