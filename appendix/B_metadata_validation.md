# Appendix B — Metadata validation

Sources: the validation workbooks `Tables key generations.xlsx` and `Table title generation.xlsx`, `llm_tbl_generate.py`, `quality_check/benchmark_tbls.json`, `config.yaml`.

## B.1 Primary-key validation

### Collection and denominator
The WikiTabGen benchmark has 100 tables. Validation covers the **91 single-column-key tables**; the 9 composite-key tables are excluded (the prompt returns one column). Every prompt sheet's table names match the single-key set exactly.

Correct = generated key equals the annotated `keys` column (exact string match). The five errors (GT → generated): `Element → Z`, `Title → Episode No`, `Author → Book`, `Song → No.`, `Title → Series #`.

### Prompt configurations

| Prompt | Change | n | Correct | Accuracy (%) |
|---|---|---|---|---|
| 1 | Baseline: title + sample + subject-first CoT | 91 | 68 | 74.7 |
| 2 | Sample as HTML | 91 | 71 | 78.0 |
| 3 | Extra "match the subject" step | 91 | 65 | 71.4 |
| 4 | No title | 91 | 70 | 76.9 |
| 5 | No sample | 91 | 57 | 62.6 |
| 6 | "Key is probably leftmost" hint | 91 | 63 | 69.2 |
| 7 | Sample as JSON, no uniqueness | 91 | 74 | 81.3 |
| 8 | JSON sample + uniqueness flags | 91 | 86 | **94.5** |

### Model
Key detection and title generation were done with GPT-4.1 (`gpt-4.1-2025-04-14`, `title_and_key_model` in `config.yaml`). Temperature was 0 for all validation runs.

### Final prompt (Prompt 8)
Identical to `KEY_PROMPT` in `llm_tbl_generate.py`. `{DATA_SAMPLE}` is 3 rows (`random_state=1`) as a column dictionary; `{TABLE_COLUMNS}` is `"Col (unique), Col2 (not-unique), ..."`.

## B.2 Title validation

### Reference titles
The reference is the human-written table title of the WikiTabGen benchmark (arXiv 2406.10922, github.com/analysis-bots/WikiTabGen), stored as `table_title` in `benchmark_tbls.json`. Titles are generated for the same 91 tables.

### Configurations and sample sizes

| Configuration | Tables scored |
|---|---|
| Column names only (`No_sample_data`) | 91 |
| With data sample (`Sample_data`) | 91 |
| With column metadata (`Metadata_sample`) | 89 |

### Automatic metrics
Scores are per table, then averaged (macro mean) across tables.

| Configuration | BLEU | METEOR | R-1 | R-2 | R-L |
|---|---|---|---|---|---|
| Column names only | 0.2211 | 0.6118 | 0.649 | 0.4243 | 0.6024 |
| With data sample | 0.2215 | 0.6167 | 0.6373 | 0.4122 | 0.5893 |
| With column metadata | **0.2558** | 0.6054 | 0.6168 | 0.4254 | 0.5824 |

### Manual score
A single rater, one of the authors, scored each generated title against its reference title on a 0–1 scale using conciseness, relevance/descriptiveness, completeness and accuracy.

### LLM score (additional)
An LLM judge also scored each title (means 0.89 names-only, 0.85 data sample; not run for metadata) and ranked the three configurations (means 0.80 / 0.78 / 0.76, over 88 tables).
