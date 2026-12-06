# Evaluation-prompt example

Source table: [european_athletics_championships_1986.csv](../quality_check/tables/european_athletics_championships_1986.csv) (Wikipedia article: [1986 European Athletics Championships](https://en.wikipedia.org/wiki/1986_European_Athletics_Championships)).
Templates: [`llm_generation/prompts.yaml`](../llm_generation/prompts.yaml) (`count_rows`, `numerical_greater_than`,
wrappers, `single_value_retrieval_instruction`). Title and key: the WikiTabGen reference metadata of the table.

Templated question: `` Count the number of rows where the `Gold` column is greater than 3 inclusive ``
SQL: `` SELECT COUNT(*) FROM tbl WHERE "Gold" >= 3 ``

**Expected answer: 4** — rows: Soviet Union (11), East Germany (11), Great Britain (8), Bulgaria (3).
Multiple-choice options: `int(4/1.5)`, `4`, `int(4*1.5)`, shuffled: ['2', '6', '4'].

## Closed-book, free-form
```text
Assume a factual table titled 'medals table of 1986 European Athletics Championships' with a primary key column named 'Nation':
Count the number of rows where the `Gold` column is greater than 3 inclusive
Answer with the exact value only. No sentences or punctuation.
```

## Closed-book, multiple-choice
```text
Assume a factual table titled 'medals table of 1986 European Athletics Championships' with a primary key column named 'Nation':
Count the number of rows where the `Gold` column is greater than 3 inclusive
Select one from the following options: ['2', '6', '4']
Answer with the exact value only. No sentences or punctuation.
```

## Open-book, free-form
```text
Given a factual table titled 'medals table of 1986 European Athletics Championships':
Rank,Nation,Gold,Silver,Bronze,Total
1,Soviet Union,11,13,12,36
2,East Germany,11,10,8,29
3,Great Britain,8,2,5,15
4,Bulgaria,3,4,1,8
5,Italy,2,6,2,10
6,West Germany,2,4,5,11
7,France,1,1,2,4
8,Spain,1,0,2,3
9,Czechoslovakia,1,0,0,1
9,Norway,1,0,0,1
9,Portugal,1,0,0,1
9,Switzerland,1,0,0,1
13,Sweden,0,1,2,3
14,Romania,0,1,1,2
15,Finland,0,1,0,1
16,Netherlands,0,0,2,2
17,Poland,0,0,1,1
Question: Count the number of rows where the `Gold` column is greater than 3 inclusive.
Answer with the exact value only. No sentences or punctuation.
```

## Open-book, multiple-choice
```text
Given a factual table titled 'medals table of 1986 European Athletics Championships':
Rank,Nation,Gold,Silver,Bronze,Total
1,Soviet Union,11,13,12,36
2,East Germany,11,10,8,29
3,Great Britain,8,2,5,15
4,Bulgaria,3,4,1,8
5,Italy,2,6,2,10
6,West Germany,2,4,5,11
7,France,1,1,2,4
8,Spain,1,0,2,3
9,Czechoslovakia,1,0,0,1
9,Norway,1,0,0,1
9,Portugal,1,0,0,1
9,Switzerland,1,0,0,1
13,Sweden,0,1,2,3
14,Romania,0,1,1,2
15,Finland,0,1,0,1
16,Netherlands,0,0,2,2
17,Poland,0,0,1,1
Question: Count the number of rows where the `Gold` column is greater than 3 inclusive.
Select one from the following options: ['2', '6', '4']
Answer with the exact value only. No sentences or punctuation.
```
