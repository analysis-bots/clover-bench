# Examples

Reproducible examples for the paper appendix, built from
[`quality_check/tables/european_athletics_championships_1986.csv`](../quality_check/tables/european_athletics_championships_1986.csv).

- [metadata_example.md](metadata_example.md) — filled title and primary-key prompts, with the expected title and key.
- [evaluation_example.md](evaluation_example.md) — one Count question in all four settings, with its SQL and expected answer (4).
- [prompt_wording.md](prompt_wording.md) — the appendix's edited prompt wording next to the wording used in the runs.

Rebuild (no LLM call; needs the project dependencies):

```bash
python examples/build_examples.py
```
