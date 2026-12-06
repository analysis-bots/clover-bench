# Metadata-generation example

Source table: [european_athletics_championships_1986.csv](../quality_check/tables/european_athletics_championships_1986.csv) (Wikipedia article: [1986 European Athletics Championships](https://en.wikipedia.org/wiki/1986_European_Athletics_Championships), table id `1822278-5`).
Prompts: `TITLE_PROMPT` and `KEY_PROMPT` in [`llm_tbl_generate.py`](../llm_tbl_generate.py), filled exactly as in that file.
Model: `title_and_key_model` in `config.yaml` (`gpt-4.1-2025-04-14`), temperature 0.

## 1. Title prompt
```text
Given the following article name: '1986 European Athletics Championships', and the following columns along with some metadata about each column:
`Rank` - max value: 17, min value: 1, number of distinct values: 14, random sample data: [4, 14, 8, 3, 7]. 
`Nation` - max value: West Germany, min value: Bulgaria, number of distinct values: 17, random sample data: ['Bulgaria', 'Romania', 'Spain', 'Great Britain', 'France']. 
`Gold` - max value: 11, min value: 0, number of distinct values: 6, random sample data: [3, 0, 1, 8, 1]. 
`Silver` - max value: 13, min value: 0, number of distinct values: 7, random sample data: [4, 1, 0, 2, 1]. 
`Bronze` - max value: 12, min value: 0, number of distinct values: 6, random sample data: [1, 1, 2, 5, 2]. 
`Total` - max value: 36, min value: 1, number of distinct values: 10, random sample data: [8, 2, 3, 15, 4]. 

I want you to describe the table title in one single sentence.
Don't repeat any columns in your response.
Response only the sentence concisely.
Examples of table descriptions:
    "Riders who took part in 2009 Tour de France"
    "Delegates of Miss New York USA 2012"
    "Vital statistics of Serbia's demographics"
```

**Reference title** (human-written, WikiTabGen `table_title`): `medals table of 1986 European Athletics Championships`

## 2. Primary-key prompt
`{TABLE_TITLE}` receives the generated title; the reference title is used here so the example does not depend on a model call.
```text
Based on the table title: 1986 European Athletics Championships, table description: medals table of 1986 European Athletics Championships
and some sample data: {'Rank': [4, 14, 8], 'Nation': ['Bulgaria', 'Romania', 'Spain'], 'Gold': [3, 0, 1], 'Silver': [4, 1, 0], 'Bronze': [1, 1, 2], 'Total': [8, 2, 3]}
I need you to use Chain of Thought, first figure out the subject of the table based on its title,
for example if the title is "List of countries by population" the subject is "countries".

what is the most probable key-column out of the following columns (I mentioned for each column if it's unique or not): 
Rank (not-unique), Nation (unique), Gold (not-unique), Silver (not-unique), Bronze (not-unique), Total (not-unique) ?

Response with the following format: "Key: 'YOUR_ANSWER'"
without any further explanation.
```

**Expected answer:** `Key: 'Nation'` (WikiTabGen `keys`).
