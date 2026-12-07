# Prompt wording: paper appendix vs. reported runs

The appendix figures (Figs. 9–12) show prompts whose English was edited for clarity.
The runs used the wording below. Placeholders and structure are the same.
Filled examples: [metadata_example.md](metadata_example.md), [evaluation_example.md](evaluation_example.md).

## Fig. 9 — Title generation
Run version: `TITLE_PROMPT` in [`llm_tbl_generate.py`](../llm_tbl_generate.py).

| Appendix (edited) | Run |
|---|---|
| Given the article name '{ARTICLE_NAME}' and the following columns with their metadata: | Given the following article name: '{ARTICLE_NAME}', and the following columns along with some metadata about each column: |
| {DATA_SAMPLE} | {DATA_SAMPLE} |
| Describe the table in one concise sentence. | I want you to describe the table title in one single sentence. |
| Do not repeat the column names in your response. | Don't repeat any columns in your response. |
| Return only that sentence. | Response only the sentence concisely. |
| Examples of table descriptions: (same 3 examples) | Examples of table descriptions: (same 3 examples) |

## Fig. 10 — Primary-key identification
Run version: `KEY_PROMPT` in [`llm_tbl_generate.py`](../llm_tbl_generate.py).

| Appendix (edited) | Run |
|---|---|
| Given the article name {ARTICLE_NAME}, the table description {TABLE_TITLE}, | Based on the table title: {ARTICLE_NAME}, table description: {TABLE_TITLE} |
| and the following sample records: {DATA_SAMPLE} | and some sample data: {DATA_SAMPLE} |
| Reason step by step, first identifying the subject of the table from its title. | I need you to use Chain of Thought, first figure out the subject of the table based on its title, |
| For example, the subject of "List of countries by population" is "countries". | for example if the title is "List of countries by population" the subject is "countries". |
| Which of the following columns is the most likely primary key? Each column is annotated to indicate whether its values are unique. {TABLE_COLUMNS} | what is the most probable key-column out of the following columns (I mentioned for each column if it's unique or not): {TABLE_COLUMNS} ? |
| Use the following response format: "Key: 'YOUR_ANSWER'" | Response with the following format: "Key: 'YOUR_ANSWER'" |
| Do not include any additional explanation. | without any further explanation. |

## Fig. 11 — Question rephrasing
Run version: [appendix C.5, "Prompt used in the reported runs"](../appendix/C_prompts_and_examples.md#c5-rephrasing)
(input: the full closed-book task; no SQL or result).
Current code: `rephrasing` in [`llm_generation/prompts.yaml`](../llm_generation/prompts.yaml)
(adds the SQL query and result, may answer `REJECT`; not used for the reported runs; `rephrase: false` by default).

| Appendix (edited) | Run |
|---|---|
| Transform the structured task below into a single natural-language question. | Transform the structured task below into a single, natural language question. |
| Write a natural question that conveys the table context through its title without explicitly stating "Assume a table...". | Your goal is to write a question that sounds natural and implies the context of the table (from the title) without explicitly stating "Assume a table...". |
| 3. Cleanliness: Remove technical terms such as "rows", "columns", "primary key", and instructions about the output format | 3. **Cleanliness**: Remove technical terms like "rows", "columns", "primary key", or instructions about the output format |
| {STRUCTURED_TASK} | the closed-book task text |
| — | Multiple-choice variant: extra guideline "**Options**: ... you **must include them** at the end of the question" |

## Fig. 12 — Evaluation wrappers
Run version: `*_wrapper` keys in [`llm_generation/prompts.yaml`](../llm_generation/prompts.yaml). Identical except:

| Appendix (edited) | Run |
|---|---|
| Select one of the following options: [...] | Select one from the following options: [...] |
| Base wrappers only | Model-specific variants: `*_anti_refusal` (Claude Opus 4.8), `*_no_sql` (Llama), see appendix C |
