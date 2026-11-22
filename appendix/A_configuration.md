# Appendix A — Configuration

Source of truth: `config.yaml` and `wikiparser.py` (`WikiTableParser`), plus `utils/utils.py` (fetching, popularity, temporal check).

## A.1 Numerical thresholds

| Parameter | Config key | Value | Exact rule in code |
|---|---|---|---|
| Minimum rows | `minimum_table_size.rows` | 8 | Raw table rejected if rows < 8; re-checked after cleaning (rows < 8 → rejected). |
| Minimum columns | `minimum_table_size.columns` | 2 | Same, columns < 2, before and after cleaning. |
| Minimum popularity | `minimum_popularity` | 1 | Mean monthly page views of the source article, over a 730-day window, truncated to an integer. Page dropped if mean `<` 1 (inclusive minimum). |
| Maximum column NULL fraction | `maximum_column_null_values` | percent, 0.40 | Column dropped if `NULL count / rows > 0.40` (strictly greater). |
| Maximum mixed types | `maximum_mixed_types` | abs, 3 | Column dropped if `min(#numeric, #string) > 3` — i.e. **more than** 3 minority-type values. |
| Maximum cell length | `maximum_cell_length` | 108 | Any column with a raw cell of `len(str(cell)) > 108` is **removed** (before cleaning); the table is then rejected only if fewer than 2 columns remain. |
| Temporal look-back | `is_consistent(years_ago=1)` | 365 days | Page revision at or before today − 365 days (latest such revision) is compared with the current one: headers, shape, and every cell (as strings) must be equal. |
| Tables per fetch run | `run_tables_to_fetch` | 1 | The fetch run stops after this many accepted tables. Independently, only the first table on a page that passes the parsing checks is taken. |

Row-level NULLs: there is **no** row-level NULL threshold (stated in `config.yaml`). Only rows that are entirely NULL are removed.

**Column removal and table rejection.** The columns dropped for an over-long cell, mixed types or too many NULLs are removed individually. If the table is left with fewer than 2 columns (or fewer than 8 rows) it is dropped. If `drop_table_on_column_removal` is on, the table is dropped as soon as any of these three rules removes a column. In the released configuration the flag is `false`. There is no ratio or count of removed columns beyond this.

## A.2 Exclusion lists

### Column-header blacklist (`drop_columns_blacklist`)

`Notes`, `Reference`, `References`, `Ref`, `Ref.`, `Note`, `Remarks`, `Remarks/Notes`, `Remarks/Note`, `Remarks/Ref.`, `Reference/Note`, `No.`

**Positional condition:** a blacklisted column is dropped only if the first blacklisted match is the **first or last column** of the table (`drop_irrelevant_columns`, `wikiparser.py` lines 172–191). When that condition holds, all blacklist matches are dropped; columns with an empty header (`''`) are treated as blacklisted too.

### NULL indicators (`null_chars`)

`—` (em dash), `-` (hyphen), `–` (en dash), `none`, and the empty string. Matching is exact and case-sensitive.

### Special markers (`special_chars`)

Link marker `∟`, style marker `∫`. These are injected during HTML parsing to track links and styled cells, then stripped. `remove_data_different_style_from_headers: false` (feature off).

### Table-level rejection rules (hard-coded in `WikiTableParser.run`, in order)

1. Fewer than 8 rows or 2 columns.
2. MultiIndex (multi-level) headers.
3. Empty headers (columns equal to `range(n)`).
4. Any header matching `\w+\.\d` (pandas duplicate-column suffix, e.g. `Year.1`).
5. Fewer than 2 columns left after removing columns that contain a raw cell longer than 108 characters.
6. Non-ASCII content — **disabled** (`only_ascii_chars: false`).
7. After cleaning: any header that is NaN or `Unnamed:` (except a leading `Unnamed: 0`, renamed to `Year` when all values lie in 1000–3000).
8. After cleaning: rows < 8 or columns < 2.

Article titles: only ASCII titles are used when discovering pages (`get_articles_to_parse`).

## A.3 Cleaning rules

Order in `clean_df`: leading-column handling → `drop_irrelevant_columns` → row rules → cell rules → column rules (mixed types) → trailing aggregation row → NULL check.

| Rule | Config | Setting |
|---|---|---|
| Remove parenthesised text from headers | `header_manipulations.remove_data_inside_parentheses` | on |
| …but keep unit parentheses (e.g. `Area (km2)`) | `keep_unit_parentheses` | on |
| Remove `[...]` from headers | `remove_data_inside_square_brackets` | on |
| Remove parenthesised text from cells | `cell_manipulations.remove_data_inside_parentheses` | on |
| Remove `[...]` from cells | `cell_manipulations.remove_data_inside_square_brackets` | on |
| Trailing aggregation row | `last_row_agg_mechanism` | on: last row dropped if its first or last cell is a string/NaN while the rest of that column is numeric |
| Drop all-NULL rows | (hard-coded) | on |
| Drop table when a column is removed by the over-long-cell, mixed-type or NULL-fraction rule | `drop_table_on_column_removal` | **false** (disabled); otherwise a table is dropped only if fewer than 2 columns remain |

Recognised date formats (`known_dates_format`, 14 distinct): `%d %b`, `%d %B`, `%d/%m/%Y`, `%Y-%m-%d`, `%b %d %Y`, `%d-%m-%Y`, `%m/%d/%Y`, `%d %b %Y`, `%b %Y`, `%B %Y`, `%B %d %Y`, `%B %d`, `%b %d`, `%d %B %Y`.

## A.4 Fetching procedure (Stage A)

Random two-letter title prefixes → Wikipedia search `insource:"wikitable" intitle:Xx*` with `srlimit=500` and random offset in 0–9500, up to 1000 iterations. Tables are parsed (§A.2–A.3), then checked for temporal consistency (365 days), then popularity (730-day mean), then written to CSV.

## A.5 Title and primary-key generation

Model `gpt-4.1-2025-04-14` (`title_and_key_model`), using `TITLE_PROMPT` (one-sentence description, must not repeat column names) and `KEY_PROMPT` (chain-of-thought: infer table subject, pick most probable key column given per-column uniqueness flags). Prompts are in `llm_tbl_generate.py`.
