# Appendix D — Scoring and judge validation

Sources: `wikiparser.py` (`try_cast`), `llm_generation/prompts_generation.py` (`_match_exact`, `_parse_list_response`, `f1_score_sets`), `config.yaml` (`null_chars`, `known_dates_format`), and `D_judge_labels.csv` (this folder).

## D.1 Value normalization

Each response and each reference value goes through `try_cast`, in this order:

1. `None` and NaN become NULL. Any value listed in `null_chars` (`—`, `-`, `none`, `–`, empty string) also becomes NULL.
2. Integers and floats are returned unchanged.
3. Text: the dashes `−`, `–` and `—` become `-`, double quotes are removed, and surrounding whitespace is trimmed.
4. The text is cast to an integer, otherwise to a float, after removing commas and spaces (`"1,234"` → `1234`).
5. Text that contains no space, `/` or dash is kept as it is. Text that contains `:` is also kept as it is.
6. Otherwise the text is parsed as a date. If it matches one of the 14 formats in `known_dates_format`, it is rewritten in that format; otherwise it is kept as it is.

Matching is case-sensitive. Aliases and abbreviations are not expanded (`UAE` ≠ `United Arab Emirates`), and ordinals are not mapped to numbers (`3rd` ≠ `3`).

## D.2 Answer extraction and correctness

| Task | Extraction | Correct when |
|---|---|---|
| RR-Single | The whole response; if that fails, its last nonempty line | The normalized value equals the reference (`_match_exact`) |
| Count | Same as RR-Single | Same as RR-Single |
| RR-List | The last nonempty line, split on commas, with each item normalized (`_parse_list_response`) | The predicted set equals the reference set (F1 = 1) |
| Min / Max | Same as RR-List | The predicted set equals the full set of tied entities (F1 = 1) |

- The code stores F1 for set answers. A response counts as correct only when F1 = 1, so order and duplicates do not matter, but a missing or extra item makes the answer wrong.
- Only the last line is used. A correct value that appears earlier in the reasoning is not credited.
- The same rules apply to closed-book, open-book and both multiple-choice settings. In multiple choice, the model must return the option values themselves. Option letters or positions are not read as answers.
- An empty or missing response is wrong.

## D.3 Judge validation

### Population
Closed-book responses from all 10 models. Two groups are excluded:
- RR-List, because its answers are sets.
- Min/Max questions with more than one tied reference entity.

| Group | Responses in population |
|---|---|
| RR-Single | 4,780 |
| Count | 14,380 |
| Minimum selection | 7,080 |
| Maximum selection | 7,680 |

### Sample
- Minimum and maximum selection are sampled as two separate groups.
- Strata: model (10) × group (4) × stored outcome (correct / incorrect). That makes 80 strata, with 5 responses drawn from each, so 400 in total.
- Draw: `pandas.DataFrame.sample(5, random_state=0)` within each stratum. The 400 rows were then shuffled with `random_state=1` and numbered 0–399.
- Exact-match labels were recomputed from the saved responses using the rules in D.2. After recomputation, 180 responses are correct and 220 are incorrect, so the sample is close to balanced but not exactly 200/200.

### Judge
- Model: Claude Sonnet 5.5 (`claude-sonnet-5-5`).
- Each pair was labelled 1 if the response is semantically equivalent to the reference answer, and 0 otherwise.
- The labelling was done interactively in a Claude Code session. No standalone judge prompt template was used.
- For each pair, the judge saw the id, the group, the reference answer and the response. It did not see the exact-match label.
- The judge is a single model. No second judge or human checked its labels.

### Paired labels
`D_judge_labels.csv` holds one row per pair, with these columns:
- `id`
- `task`
- `reference`
- `response_shown_to_judge`
- `exact_match` (0/1)
- `judge` (0/1)

The model name for each pair was not kept.

### Agreement

| Group | Pairs | Correct (exact match) | Correct (judge) | Agreement | Disagreements |
|---|---|---|---|---|---|
| RR-Single | 100 | 47 | 51 | 96% | 4 |
| Count | 100 | 42 | 42 | 100% | 0 |
| Minimum selection | 100 | 48 | 48 | 100% | 0 |
| Maximum selection | 100 | 43 | 43 | 100% | 0 |
| **Overall** | **400** | **180** | **184** | **99.0%** | **4** |

Cohen's κ = 0.98. κ = (p_o − p_e) / (1 − p_e), where p_e = p·q + (1 − p)(1 − q), and p and q are the exact-match and judge pass rates.

All four disagreements are RR-Single responses that the judge accepted and exact match rejected:

| id | Reference | Response |
|---|---|---|
| 299 | Maxwell AFB | Maxwell AFB, AL |
| 332 | 3rd | 3 |
| 336 | 1st | 1 |
| 399 | UAE | United Arab Emirates |

The judge did not reject any response that exact match accepted.

### Bootstrap
The 95% CI for κ comes from a percentile bootstrap:
- The 400 pairs were resampled with replacement 2,000 times, using `random_state` = 0 … 1999.
- κ was computed for each resample.
- The CI is the 2.5th and 97.5th percentiles: 0.958–0.995, reported as 0.96–0.99.

```python
import numpy as np, pandas as pd
d = pd.read_csv("D_judge_labels.csv")[["exact_match", "judge"]]
def kappa(e, j):
    po = (e == j).mean(); p, q = e.mean(), j.mean()
    pe = p*q + (1-p)*(1-q); return (po - pe) / (1 - pe)
print(kappa(d.exact_match, d.judge))                      # 0.980
bs = [kappa(*d.sample(len(d), replace=True, random_state=i).T.values) for i in range(2000)]
print(np.percentile(bs, [2.5, 97.5]))                     # [0.958 0.995]
```

The sample is stratified, so these figures describe the sample, not the natural mix of responses.
