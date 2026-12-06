# Appendix C — Prompts and examples

Sources: `llm_generation/prompts.yaml`, `llm_generation/prompts_generation.py`, `utils/utils.py`, `llm_generation/batch.py`, `config.yaml`.

## C.1 Matched example (CB-FF, CB-MC, OB-FF, OB-MC)

One Count question on the table of `https://en.wikipedia.org/wiki/1990_Ben_Hogan_Tour` (30 rows, 5 columns). **Reference answer: 3** (Texas rows: South Texas Open, Amarillo Open, El Paso Open). **Distractors: 2 and 4** (`int(3/1.5)`, `int(3*1.5)`).

Shared fields: title `Winners and details of tournaments on the 1990 Ben Hogan Tour.`, primary key `Tournament`, instruction `single_value_retrieval_instruction`.

**CB-FF** (no table, no options)
```
Assume a factual table titled 'Winners and details of tournaments on the 1990 Ben Hogan Tour.' with a primary key column named 'Tournament':
Count the number of rows where the `Location` column equals 'Texas'
Answer with the exact value only. No sentences or punctuation.
```

**CB-MC** (adds the options)
```
Assume a factual table titled 'Winners and details of tournaments on the 1990 Ben Hogan Tour.' with a primary key column named 'Tournament':
Count the number of rows where the `Location` column equals 'Texas'
Select one from the following options: ['2', '4', '3']
Answer with the exact value only. No sentences or punctuation.
```

**OB-FF** (adds the full CSV table, no options)
```
Given a factual table titled 'Winners and details of tournaments on the 1990 Ben Hogan Tour.':
Date,Tournament,Location,Purse (US$),Winner
Feb 04,Ben Hogan Bakersfield Open,California,100000,Mike Springer
Feb 11,Ben Hogan Yuma Open,Arizona,100000,Rick Pearson
Mar 04,Ben Hogan South Texas Open,Texas,100000,Brad Bell
Mar 11,Ben Hogan Baton Rouge Open,Louisiana,100000,Dicky Thompson
Mar 18,Ben Hogan Gulf Coast Classic,Mississippi,100000,Dick Mast
Mar 25,Ben Hogan Panama City Beach Classic,Florida,100000,Buddy Gardner
Apr 01,Ben Hogan Lake City Classic,Florida,100000,Jim McGovern
Apr 15,Ben Hogan Pensacola Open,Florida,100000,Dick Mast
Apr 22,Ben Hogan Gateway Open,Florida,100000,Ted Tryba
Apr 29,Ben Hogan Macon Open,Georgia,100000,Ed Humenik
May 13,Ben Hogan Knoxville Open,Tennessee,100000,Jeff Maggert
May 20,Ben Hogan Elizabethtown Open,Kentucky,100000,Dicky Thompson
Jun 03,Ben Hogan Quicksilver Open,Pennsylvania,150000,R. W. Eaks
Jun 10,Ben Hogan Quail Hollow Open,Ohio,100000,Barry Cheesman
Jun 17,Ben Hogan Fort Wayne Open,Indiana,100000,Dick Mast
Jul 01,Ben Hogan Central New York Classic,New York,100000,Tom Garner
Jul 08,Ben Hogan New Haven Open,Connecticut,100000,Jim McGovern
Jul 15,Ben Hogan New England Classic,Maine,100000,Brandel Chamblee
Jul 22,Ben Hogan Buffalo Open,New York,100000,Jeff Maggert
Aug 05,Ben Hogan Dakota Dunes Open,South Dakota,100000,Kim Young
Aug 12,Ben Hogan Kansas City Classic,Kansas,100000,Trevor Dodds
Aug 19,Ben Hogan Greater Ozarks Open,Missouri,100000,Jeff Cook
Aug 26,Ben Hogan Reflection Ridge,Kansas,100000,Tom Lehman
Sep 02,Ben Hogan Texarkana Open,Arkansas,100000,Jim McGovern
Sep 09,Ben Hogan Amarillo Open,Texas,100000,Lindy Miller
Sep 16,Ben Hogan Utah Classic,Utah,100000,John Daly
Sep 23,Ben Hogan Boise Open,Idaho,100000,Ricky Smallridge
Sep 30,Ben Hogan Reno Open,Nevada,100000,Mike Springer
Oct 07,Ben Hogan Santa Rosa Open,California,100000,Ed Humenik
Oct 21,Ben Hogan El Paso Open,Texas,100000,Mike Springer

Question: Count the number of rows where the `Location` column equals 'Texas'.
Answer with the exact value only. No sentences or punctuation.
```

**OB-MC**: the OB-FF prompt with the line `Select one from the following options: ['2', '4', '3']` inserted before the instruction.

Option order is the seeded shuffle, so `['2', '4', '3']` is fixed per question.

## C.2 Wrapper templates

Placeholders are filled by Python `str.format`. Base wrappers (all models):

```
closed_book_wrapper
Assume a factual table titled '{TABLE_TITLE}' with a primary key column named '{PRIMARY_KEY_COLUMN}':
{QUESTION}
{INSTRUCTION}

multiple_choice_wrapper
Assume a factual table titled '{TABLE_TITLE}' with a primary key column named '{PRIMARY_KEY_COLUMN}':
{QUESTION}
Select one from the following options: ['{CHOICE_1}', '{CHOICE_2}', '{CHOICE_3}']
{INSTRUCTION}

list_retrieval_multiple_choices_wrapper
Assume a factual table titled '{TABLE_TITLE}' with a primary key column named '{PRIMARY_KEY_COLUMN}':
{QUESTION}
Select all that apply from the following options: {CHOICES_LIST}
{INSTRUCTION}

open_book_wrapper
Given a factual table titled '{TABLE_TITLE}':
{FULL_CSV_TABLE}
Question: {QUESTION}.
{INSTRUCTION}

open_book_multiple_choice_wrapper
Given a factual table titled '{TABLE_TITLE}':
{FULL_CSV_TABLE}
Question: {QUESTION}.
Select one from the following options: ['{CHOICE_1}', '{CHOICE_2}', '{CHOICE_3}']
{INSTRUCTION}

open_book_list_retrieval_multiple_choices_wrapper
Given a factual table titled '{TABLE_TITLE}':
{FULL_CSV_TABLE}
Question: {QUESTION}.
Select all that apply from the following options: {CHOICES_LIST}
{INSTRUCTION}
```

The title and CSV stay at the front and the question at the end so that questions on the same table share a prompt prefix (OpenAI prefix caching).

**Table serialization**: `{FULL_CSV_TABLE}` is the whole table as CSV text: one header row, no index column, comma-separated, one line per row, followed by a blank line.

**Note:** list tasks use the "Select all that apply" wrappers; single-answer tasks use "Select one".

### Bundled open-book call (`llm_generation/batch.py`)
For OpenAI, Anthropic and Gemini, up to 15 open-book questions on the same table (`open_book_bundle_size`) are sent in one call: the table once, then a numbered list. Answers are split back to each question's own cache key; scoring is unchanged. Hugging Face models get one question per prompt.

```
Given a factual table titled '{TABLE_TITLE}':
{FULL_CSV_TABLE}

Answer the following {N} independent questions using ONLY the table above. Treat each question separately and follow its own answer-format instruction. Return a JSON object with an "answers" array containing one {"id", "answer"} entry per question id below; "answer" is the exact answer value as a string. Output ONLY the JSON object -- no explanation, no reasoning, no markdown, no text before or after it.

[1] Question: {QUESTION_1}.
{INSTRUCTION_1}
[2] Question: {QUESTION_2}.
{INSTRUCTION_2}
...
```

Output schema (all providers): `{"answers": [{"id": integer, "answer": string}]}`, enforced by OpenAI `response_format` json_schema (strict), Anthropic forced tool use, Gemini response schema. OpenAI output cap: `min(base_cap + 256 * N, 32000)`.

## C.3 Task instructions (`{INSTRUCTION}`)

| Key | Text | Used for |
|---|---|---|
| `single_value_retrieval_instruction` | Answer with the exact value only. No sentences or punctuation. | Single-value retrieval, Count |
| `list_value_retrieval_instruction` | Return the values as a comma-separated list without any additional text. | List retrieval (categorical and numerical) |
| `max_min_retrieval_instruction` | Return all matching values as a comma-separated list without any additional text. | Max, Min |

Call sites: `single_value_retrieval.py`, `count.py`, `list_retrieval.py`, `list_retrieval_numeric.py`, `max.py`, `min.py`.

**Max/Min.** The question asks for all entities tied at the extreme: "Name all the `<key>` values with the highest (lowest) `<column>` ...", followed by the instruction above. In Multiple-Choice the line "Select all that apply from the following options: [...]" is added before the instruction. The gold answer is the list of all tied values. Multiple-Choice uses the List-Retrieval wrappers, and options are the gold values plus the same number of distractor keys. Responses are parsed as comma-separated lists and scored as in List Retrieval: in free-form and multiple-choice alike, a response is correct only if the returned list equals the gold list (equivalent to F1 = 1).

Templated questions (before rephrasing): `single_value`, `list_value`, `count_rows`, `max_value`, `min_value`, plus break-down clauses `categorical_{equals,not_equals,in}` and `numerical_{greater_than,less_than,between,equals}` (all in `prompts.yaml`; numerical bounds are inclusive).

## C.4 Model-specific variants

| Variant | Models (substring match) | Replaces | Added wording |
|---|---|---|---|
| `_anti_refusal` | `claude-opus-4-8` | closed-book, list-MC (CB) | "This is a closed-book factual-recall quiz ... The table itself is intentionally NOT provided — answer from your own knowledge with your single best guess. Do not refuse ... always commit to a concrete answer." |
| `_no_sql` | `llama` | closed-book, list-MC (CB), open-book, open-book list-MC | after the question: "Answer with the actual data values, recalled from your own knowledge. Do NOT write a SQL query, code, ..." (CB); "Read the answer directly from the table above. Do NOT write a SQL query, a tool or function call, code, ..." (OB); list-MC: "Answer by copying the matching option values verbatim. Do NOT write a SQL query ..." |

All other models, and all MC single-answer wrappers, use the base wrappers. The tiers are mutually exclusive; anti-refusal wins if both match. Full text below. Reason: without the table, models either refuse (Opus 4.8) or answer with SQL instead of values (Llama).

### Full text of the variant wrappers
`_anti_refusal`:
```
This is a closed-book factual-recall quiz about a real table titled '{TABLE_TITLE}' with a primary key column named '{PRIMARY_KEY_COLUMN}'. The table itself is intentionally NOT provided — answer from your own knowledge with your single best guess. Do not refuse, do not state that the data was not provided, and do not ask for the table; always commit to a concrete answer.
{QUESTION}
{INSTRUCTION}
```
`_anti_refusal`, list-MC:
```
This is a closed-book factual-recall quiz about a real table titled '{TABLE_TITLE}' with a primary key column named '{PRIMARY_KEY_COLUMN}'. The table itself is intentionally NOT provided — choose from the options using your own knowledge and best judgement. Always select at least one option. Do not refuse, do not state that the data was not provided, and do not ask for the table.
{QUESTION}
Select all that apply from the following options: {CHOICES_LIST}
{INSTRUCTION}
```
`_no_sql`, closed-book:
```
Assume a factual table titled '{TABLE_TITLE}' with a primary key column named '{PRIMARY_KEY_COLUMN}':
{QUESTION}
Answer with the actual data values, recalled from your own knowledge. Do NOT write a SQL query, code, or any description of how the answer could be looked up — a query is not an answer.
{INSTRUCTION}
```
`_no_sql`, closed-book list-MC:
```
Assume a factual table titled '{TABLE_TITLE}' with a primary key column named '{PRIMARY_KEY_COLUMN}':
{QUESTION}
Select all that apply from the following options: {CHOICES_LIST}
Answer by copying the matching option values verbatim. Do NOT write a SQL query, code, or any description of how the answer could be looked up — a query is not an answer.
{INSTRUCTION}
```
`_no_sql`, open-book:
```
Given a factual table titled '{TABLE_TITLE}':
{FULL_CSV_TABLE}
Question: {QUESTION}.
Read the answer directly from the table above. Do NOT write a SQL query, a tool or function call, code, or any description of how the answer could be looked up — that is not an answer.
{INSTRUCTION}
```
`_no_sql`, open-book list-MC:
```
Given a factual table titled '{TABLE_TITLE}':
{FULL_CSV_TABLE}
Question: {QUESTION}.
Select all that apply from the following options: {CHOICES_LIST}
Answer by copying the matching option values verbatim. Do NOT write a SQL query, a tool or function call, code, or any description of how the answer could be looked up — that is not an answer.
{INSTRUCTION}
```

## C.5 Rephrasing

### Prompt used in the reported runs
The input is the **full closed-book task** (wrapper + templated question + instruction, as in C.1), not the bare question; no query result and no SQL are supplied.

```text
Transform the structured task below into a single, natural language question.
The task describes a query on a specific table.
Your goal is to write a question that sounds natural and implies the context of the table (from the title) without explicitly stating "Assume a table...".
Guidelines:
1.  **Context**: Incorporate the table's specific topic (e.g., from the title "1990 Ben Hogan Tour") so the question makes sense on its own.
2.  **Phrasing**: Convert technical conditions into natural language:
    - "equals 'X'" → "in X", "of X", or "is X"
    - "does not equal 'X'" → "outside of X", "other than X", or "excluding X"
    - "is either 'X' or 'Y'" → "in X or Y"
3.  **Cleanliness**: Remove technical terms like "rows", "columns", "primary key", or instructions about the output format (e.g., "exact value").

Task:
"""
<closed-book task>
"""
Natural Question:
```

A second variant is used for multiple-choice tasks; it inserts guideline 3 and renumbers the last one:

```text
3.  **Options**: If the task provides a specific list of options (e.g., "Select one from..."), you **must include them** at the end of the question (e.g., "Is it A, B, or C?").
4.  **Cleanliness**: ...
```

Settings: `gpt-5.2-2025-12-11`, reasoning effort `low`, default temperature.

### Real rephrasings of the C.1 example
| Setting | Rephrased question |
|---|---|
| Free-form | How many tournaments on the 1990 Ben Hogan Tour were held in Texas? |
| Multiple-choice | How many tournaments on the 1990 Ben Hogan Tour were held in Texas—2, 4, or 3? |

Other examples: "…held outside of Texas?" (does not equal); "…held in Texas or California?" (either/or); "What was the location of the Ben Hogan New England Classic tournament on the 1990 Ben Hogan Tour?" (single value).

### Later revision in the code (not used for the reported runs)
`rephrasing` in `prompts.yaml` takes `{TABLE_TITLE}`, the model-independent `{TEMPLATED_QUESTION}`, `{SQL_QUERY}` and `{QUERY_RESULT}`, may answer `REJECT` (rejected questions are skipped and do not count toward the generation quota), and `_rephrase` then drops a candidate when a quoted value or numeric threshold of the template is missing (`_preserves_filter_values`). The run-used prompt has none of these checks. With `rephrase: false` (the shipped default) the templated wording is evaluated. The SQL of each task can be printed with `verbose: true` in `config.yaml` (`templated_question_to_sql`).

## C.6 Multiple-choice candidates

- Retrieval, extremum: distractors are values of the target column absent from the reference answer.
- Count: options are `[int(c/1.5), c, int(1.5c)]` (example: answer 3 gives 2, 3, 4). If two options coincide, the repeat is bumped to the next unused number, so answers 0 and 1 both give 0, 1, 2.
- Option order is a shuffle seeded with `Random(f"{url}_{answer}")`, so it is reproducible.

## C.7 Models and inference settings

### Model IDs

| Model | API / hub ID | Provider path |
|---|---|---|
| Gemini 3.1 Pro | `gemini-3.1-pro-preview` | Google (batch) |
| GPT-5.5 | `gpt-5.5-2026-04-23` | OpenAI (batch) |
| Gemini 2.5 Pro | `gemini-2.5-pro` | Google (batch) |
| Claude Opus 4.6 | `claude-opus-4-6` | Anthropic (batch) |
| Claude Opus 4.8 | `claude-opus-4-8` | Anthropic (batch) |
| Qwen 3.8 2.4T | `Qwen/Qwen3.8-2.4T-A95B` | Hugging Face inference |
| Qwen 3.5 397B | `Qwen/Qwen3.5-397B-A17B` | Hugging Face inference |
| GPT-5.2 | `gpt-5.2-2025-12-11` | OpenAI (batch) |
| Llama 3.3 70B | `meta-llama/Llama-3.3-70B-Instruct` | Hugging Face inference |
| DeepSeek V3 | `deepseek-ai/DeepSeek-V3` | Hugging Face inference |

Metadata (title, key): `gpt-4.1-2025-04-14`. "Hugging Face inference" = API requests to Hugging Face's router.

### Run dates

Date of the last request stored in each model's cache (UTC).

| Model | Date |
|---|---|
| GPT-5.2 | 2026-11-03 |
| Claude Opus 4.6 | 2026-11-03 |
| Gemini 2.5 Pro | 2026-11-04 |
| GPT-5.5 | 2026-11-04 |
| Claude Opus 4.8 | 2026-11-05 |
| Gemini 3.1 Pro | 2026-11-07 |
| Qwen 3.8 2.4T | 2026-11-07 |
| Qwen 3.5 397B | 2026-11-05 |
| Llama 3.3 70B | 2026-11-04 |
| DeepSeek V3 | 2026-11-04 |
| GPT-4.1 (metadata) | 2026-10-19 |

### Inference settings

| Setting | Value |
|---|---|
| Output cap | `max_completion_tokens` 16000 (OpenAI `max_completion_tokens`; Claude `max_tokens`; Gemini `max_output_tokens`; HF `max_tokens`) |
| OpenAI reasoning models (gpt-5*) | `reasoning_effort: low`; **no temperature set** (default); gpt-4.1 ignores effort |
| Gemini | `temperature: 0.0`; thinking budget unset (SDK default) |
| Claude | extended thinking **off**; **no temperature set** (API default); consolidated bundles use forced tool-use |
| Hugging Face models | no temperature or seed set (endpoint default); `enable_thinking=False` for closed-book and MC; (`hf_ob_disable_thinking: false`); one worker; open-book questions sent one per prompt (`hf_consolidate_open_book: false`) |
| Open-book bundling | OpenAI, Anthropic, Gemini: up to 15 questions per table in one call (`open_book_bundle_size`); JSON schema / tool-use / response_schema; closed-book and MC never bundled |
| Seeds | none set for model calls; the only seed is the candidate shuffle (§C.6) |
