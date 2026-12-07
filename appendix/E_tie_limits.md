# Extremum-tie limits

Rule (now enforced in `llm_generation/prompts_generation.py` and `new_tables_tasks.py`):
at most 2 tied entities, covering at most 25% of the rows that pass the question's filter.
All tied entities stay in the reference answer.

Evaluated closed-book Min/Max questions that break the rule (`python appendix/E_tie_limits.py --data-root <folder with tbls/ and prompts_cache>`; the default is the repo root, which has no `tbls/`, so every row-count column comes out wrong):

| Tables | Questions | Ties | > 2 tied | Share > 25% | Either limit |
|---|---|---|---|---|---|
| original (ext=0) | 1810 | 334 | 190 | 258 | 296 |
| new (ext=1) | 160 | 83 | 0 | 0 | 0 |
| all | 1970 | 417 | 190 | 258 | 296 |

For ext=1, 75 of the 83 ties were matched to a row count; the other 8 come from the same
generator, which enforces both limits.
