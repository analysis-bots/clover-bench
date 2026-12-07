# Appendix E — Guessing baseline

The baseline asks: if a model had guessed at random in multiple choice, how often would it be right on the questions it got wrong in free form? The answer is about 27.0%.

Code: [`E_guessing_baseline.py`](E_guessing_baseline.py). Data: [`E_question_scores.csv`](E_question_scores.csv), with one row per model, question and setting. Run it from this folder:

```
python E_guessing_baseline.py
```

## E.1 Questions included
- All 4,604 questions per model, with their closed-book (free-form) score.
- List questions with more than 7 correct answers are left out (20 questions).
- Min/Max questions from the original tables whose answer is a tie are left out. The 83 tied Min/Max questions from the new tables are kept.

## E.2 Chance of a random guess, per question

| Question type | Options shown | Correct options | Guess model | Chance |
|---|---|---|---|---|
| RR-Single, Count, untied Min/Max | 3 | 1 | Pick one option at random | 1/3 |
| Tied Min/Max (new tables, T tied entities) | 2T | T | Same as RR-List | 1 / (2T · C(2T, T)) |
| RR-List with K correct answers | 2K | K | Pick a subset size from 1 to 2K at random, then a subset of that size at random | 1 / (2K · C(2K, K)) |

All 83 tied questions have T = 2, so their chance is 1/24 (4.17%), not 1/3. Before this fix they were counted at 1/3, which gave 27.6% pooled (per model 27.0–28.0).

A list guess is right only if it picks exactly the K correct options, with nothing missing and nothing extra.

| K | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| Chance (%) | 4.17 | 0.83 | 0.18 | 0.040 | 0.009 | 0.002 |

## E.3 Conditioning on free-form errors
- For each model, only the questions it got wrong in closed-book are kept.
- A question counts as wrong when its score is below 1. A list answer is wrong unless F1 = 1.
- Each model has its own set of wrong questions, so each model has its own baseline.

## E.4 Aggregation
- **Per model:** the mean chance over that model's wrong questions. This is the expected multiple-choice accuracy of a pure guesser on those questions.
- **Pooled:** the mean chance over all wrong questions of all 10 models.

| Model | Baseline (%) |
|---|---|
| Gemini 3.1 Pro | 26.4 |
| Gemini 2.5 Pro | 26.6 |
| GPT-5.5 | 26.7 |
| Qwen 3.8 2.4T | 27.0 |
| Claude Opus 4.6 | 27.0 |
| Claude Opus 4.8 | 27.0 |
| Qwen 3.5 397B | 27.1 |
| GPT-5.2 | 27.1 |
| Llama 3.3 70B | 27.1 |
| DeepSeek V3 | 27.4 |
| **Pooled** | **27.0** |

The baseline is a little below 1/3 because some wrong answers are list or tied Min/Max questions, where a random guess almost never succeeds.
