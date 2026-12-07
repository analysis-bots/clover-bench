"""Count the evaluated Min/Max questions that break the extremum-tie limits.

Limits (llm_generation/prompts_generation.py): at most MAX_TIED_ENTITIES entities may share the
extreme value, and together they may cover at most MAX_TIED_SHARE of the rows that pass the
question's filter (all filtered rows, as in new_tables_tasks.py).

Each evaluated question in E_question_scores.csv is matched to its cached prompt (prompts_cache)
by (Min/Max, break_down, reference answer, table rows); the filter is then re-applied to the
table to count the qualifying rows.

Run from the repository root (needs local_dbs/ and tbls/):
    python appendix/E_tie_limits.py [--data-root PATH]
"""
import argparse
import ast
import json
import os
import re

import diskcache
import pandas as pd

MAX_TIED_ENTITIES = 2
MAX_TIED_SHARE = 0.25

HERE = os.path.dirname(os.path.abspath(__file__))
Q_RE = re.compile(r"^Name (?:all )?the `(.+?)`(?: values)? with the (highest|lowest) `(.+?)` column where (.+)$", re.M)


def _num(x):
    x = x.strip()
    try:
        return float(x)
    except ValueError:
        return None


def qualifying_mask(df, cond):
    """Pandas mask for a templated WHERE clause, matching the generators' own filters."""
    m = re.match(r"(?:the )?`(.+?)` column (.*)$", cond.strip(), re.S)
    if not m or m.group(1) not in df.columns:
        return None
    s, rest = df[m.group(1)], m.group(2)
    if rest.startswith("does not equal '") and rest.endswith("'"):
        return s.astype(str) != rest[16:-1]
    if rest.startswith("equals '") and rest.endswith("'"):
        return s.astype(str) == rest[8:-1]
    if rest.startswith("is either '") and rest.endswith("'"):
        a, _, b = rest[11:-1].partition("' or '")
        return s.astype(str).isin([a, b])
    s = pd.to_numeric(s, errors="coerce")
    for pat, f in ((r"is greater than (.+) inclusive$", lambda v: s >= v[0]),
                   (r"is less than (.+) inclusive$", lambda v: s <= v[0]),
                   (r"is between (.+) and (.+) inclusive$", lambda v: s.between(v[0], v[1])),
                   (r"equals (.+)$", lambda v: s == v[0])):
        mm = re.match(pat, rest, re.S)
        if mm:
            vals = [_num(g) for g in mm.groups()]
            return None if None in vals else f(vals)
    return None


def build_index(root):
    """(type, break_down, answer, n_rows) -> number of qualifying rows, from the prompts cache."""
    pc = diskcache.Cache(f"{root}/local_dbs/cache/prompts_cache.db")
    tables = diskcache.Cache(f"{root}/local_dbs/tables/generated_tables.db")
    index = {}
    for url in pc.iterkeys():
        if url not in tables:
            continue
        cfg = json.loads(tables[url])
        path = f"{root}/tbls/{cfg['page_id']}_{cfg['table_idx']}.csv"
        if not os.path.isfile(path):
            continue
        df = None
        for key, entry in pc[url].items():
            m = re.match(r"(max|min)_(?:all_)?(?:categorical|numerical)_(\w+?)_closed_book$", key)
            if not m:
                continue
            q = Q_RE.search(entry["q"])
            if not q:
                continue
            if df is None:
                df = pd.read_csv(path)
            mask = qualifying_mask(df, q.group(4))
            if mask is None or q.group(3) not in df.columns:
                continue
            n_qual = int(mask.sum())
            answer = entry["a"] if isinstance(entry["a"], list) else [entry["a"]]
            index[(m.group(1).capitalize(), m.group(2), str(answer), df.shape[0])] = n_qual
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.dirname(HERE))
    ap.add_argument("--scores", default=f"{HERE}/E_question_scores.csv")
    args = ap.parse_args()

    d = pd.read_csv(args.scores, dtype={"gold": str})
    d = d[d.type.isin(["Min", "Max"]) & (d.test_type == "closed_book")]
    # Every model answers the same questions: count each question once.
    d = d[d.model == d.model.iloc[0]].copy()
    d["n_tied"] = d.gold.map(lambda g: len(ast.literal_eval(g)) if str(g).startswith("[") else 1)

    index = build_index(args.data_root)
    d["n_qualifying"] = [index.get((r.type, r.break_down, str(ast.literal_eval(r.gold)) if str(r.gold).startswith("[") else str([r.gold]),
                                    r.number_of_rows)) for r in d.itertuples()]
    d["too_many"] = d.n_tied > MAX_TIED_ENTITIES
    d["too_large_share"] = (d.n_tied > 1) & (d.n_tied / d.n_qualifying > MAX_TIED_SHARE)

    rows = []
    for ext, g in [("original (ext=0)", d[d.ext == 0]), ("new (ext=1)", d[d.ext == 1]), ("all", d)]:
        ties = g[g.n_tied > 1]
        rows.append({
            "tables": ext,
            "questions": len(g),
            "ties": len(ties),
            f"> {MAX_TIED_ENTITIES} tied": int(ties.too_many.sum()),
            f"share > {MAX_TIED_SHARE:.0%}": int(ties.too_large_share.sum()),
            "either limit": int((ties.too_many | ties.too_large_share).sum()),
            "ties without row count": int(ties.n_qualifying.isna().sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
