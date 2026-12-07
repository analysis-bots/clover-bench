"""Rebuild the repository examples from a source table in quality_check/tables/ (no LLM call).

Writes examples/metadata_example.md and examples/evaluation_example.md.
Run from the repository root with the project venv:
    python examples/build_examples.py
"""
import json
import os
import random
import sqlite3
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from llm_tbl_generate import TITLE_PROMPT, KEY_PROMPT  # noqa: E402
from utils.utils import get_sample  # noqa: E402
from wikiparser import WikiTableParser  # noqa: E402

TABLE = "european_athletics_championships_1986.csv"
TABLE_LINK = f"../quality_check/tables/{TABLE}"
OUT = os.path.join(ROOT, "examples")


def fence(text):
    return f"```text\n{text.strip()}\n```"


def main():
    df = pd.read_csv(f"{ROOT}/quality_check/tables/{TABLE}")
    meta = next(v for v in json.load(open(f"{ROOT}/quality_check/benchmark_tbls.json")).values()
                if v["file"] == TABLE)
    article = meta["pgTitle"]
    wiki_url = "https://en.wikipedia.org/wiki/" + article.replace(" ", "_")

    # ---- Metadata generation (same calls as llm_tbl_generate.py) ----
    parser = WikiTableParser()
    title_prompt = TITLE_PROMPT.format(ARTICLE_NAME=article, DATA_SAMPLE=get_sample(df, parser.try_cast),
                                       TABLE_COLUMNS=list(df.columns)).strip()
    ref_title = meta["table_title"]
    uniqueness = ", ".join(f"{k} ({'unique' if df[k].is_unique else 'not-unique'})" for k in df)
    key_prompt = KEY_PROMPT.format(ARTICLE_NAME=article, TABLE_TITLE=ref_title,
                                   DATA_SAMPLE=df.sample(n=3, random_state=1).to_dict("list").__str__(),
                                   TABLE_COLUMNS=uniqueness).strip()
    with open(f"{OUT}/metadata_example.md", "w") as f:
        f.write(f"""# Metadata-generation example

Source table: [{TABLE}]({TABLE_LINK}) (Wikipedia article: [{article}]({wiki_url}), table id `{meta['wikiId']}`).
Prompts: `TITLE_PROMPT` and `KEY_PROMPT` in [`llm_tbl_generate.py`](../llm_tbl_generate.py), filled exactly as in that file.
Model: `title_and_key_model` in `config.yaml` (`gpt-4.1-2025-04-14`), temperature 0.

## 1. Title prompt
{fence(title_prompt)}

**Reference title** (human-written, WikiTabGen `table_title`): `{ref_title}`

## 2. Primary-key prompt
`{{TABLE_TITLE}}` receives the generated title; the reference title is used here so the example does not depend on a model call.
{fence(key_prompt)}

**Expected answer:** `Key: '{meta['keys'][0]}'` (WikiTabGen `keys`).
""")

    # ---- Evaluation prompt (Count, numerical_greater_than; same templates as llm_generation/) ----
    prompts = yaml.safe_load(open(f"{ROOT}/llm_generation/prompts.yaml"))
    key, col, thr = meta["keys"][0], "Gold", 3
    question = (prompts["count_rows"].strip() + " " +
                prompts["numerical_greater_than"].strip().format(COMPARISON_COLUMN=col, THRESHOLD=thr))
    sql = f'SELECT COUNT(*) FROM tbl WHERE "{col}" >= {thr}'
    con = sqlite3.connect(":memory:")
    df.to_sql("tbl", con, index=False)
    answer = con.execute(sql).fetchone()[0]
    assert answer == int((df[col] >= thr).sum())
    choices = [str(int(answer / 1.5)), str(answer), str(int(answer * 1.5))]
    random.Random(0).shuffle(choices)
    instr = prompts["single_value_retrieval_instruction"].strip()
    c = dict(CHOICE_1=choices[0], CHOICE_2=choices[1], CHOICE_3=choices[2])
    title = ref_title
    cb_ff = prompts["closed_book_wrapper"].format(TABLE_TITLE=title, PRIMARY_KEY_COLUMN=key, QUESTION=question, INSTRUCTION=instr)
    cb_mc = prompts["multiple_choice_wrapper"].format(TABLE_TITLE=title, PRIMARY_KEY_COLUMN=key, QUESTION=question, INSTRUCTION=instr, **c)
    csv = df.to_csv(index=False).strip()
    ob_ff = prompts["open_book_wrapper"].format(TABLE_TITLE=title, FULL_CSV_TABLE=csv, QUESTION=question, INSTRUCTION=instr)
    ob_mc = prompts["open_book_multiple_choice_wrapper"].format(TABLE_TITLE=title, FULL_CSV_TABLE=csv, QUESTION=question, INSTRUCTION=instr, **c)
    rows = ", ".join(f"{r[key]} ({r[col]})" for _, r in df[df[col] >= thr].iterrows())
    with open(f"{OUT}/evaluation_example.md", "w") as f:
        f.write(f"""# Evaluation-prompt example

Source table: [{TABLE}]({TABLE_LINK}) (Wikipedia article: [{article}]({wiki_url})).
Templates: [`llm_generation/prompts.yaml`](../llm_generation/prompts.yaml) (`count_rows`, `numerical_greater_than`,
wrappers, `single_value_retrieval_instruction`). Title and key: the WikiTabGen reference metadata of the table.

Templated question: `` {question} ``
SQL: `` {sql} ``

**Expected answer: {answer}** — rows: {rows}.
Multiple-choice options: `int({answer}/1.5)`, `{answer}`, `int({answer}*1.5)`, shuffled: {choices}.

## Closed-book, free-form
{fence(cb_ff)}

## Closed-book, multiple-choice
{fence(cb_mc)}

## Open-book, free-form
{fence(ob_ff)}

## Open-book, multiple-choice
{fence(ob_mc)}
""")
    print("wrote examples/metadata_example.md and examples/evaluation_example.md")


if __name__ == "__main__":
    main()
