import os.path


from wikiparser import WikiTableParser
import pandas as pd
from io import StringIO
import json
import re
import diskcache
import git
from compared_tbls import run_compare
from utils.utils import get_sample, get_llm_response

TITLE_PROMPT = """
Given the following article name: '{ARTICLE_NAME}', and the following columns along with some metadata about each column:
{DATA_SAMPLE}
I want you to describe the table title in one single sentence.
Don't repeat any columns in your response.
Response only the sentence concisely.
Examples of table descriptions:
    "Riders who took part in 2009 Tour de France"
    "Delegates of Miss New York USA 2012"
    "Vital statistics of Serbia's demographics"
    """

KEY_PROMPT = """
Based on the table title: {ARTICLE_NAME}, table description: {TABLE_TITLE}
and some sample data: {DATA_SAMPLE}
I need you to use Chain of Thought, first figure out the subject of the table based on its title,
for example if the title is "List of countries by population" the subject is "countries".

what is the most probable key-column out of the following columns (I mentioned for each column if it's unique or not): 
{TABLE_COLUMNS} ?

Response with the following format: "Key: 'YOUR_ANSWER'"
without any further explanation.
    """

TEMPLATE = """
List {TABLE_TITLE} - as many as possible to fit into response.
The response will be formatted as JSON shown below.
Each element of the response will contain {NUM_FIELDS} fields: {COLUMNS}.

Do not output any additional text that is not in the following format:
RESPONSE FORMAT:
{RESPONSE_FORMAT} \\n
"""

TEMPLATE_ROW_EXAMPLE = """
List {TABLE_TITLE} - as many as possible to fit into response.
The response will be formatted as JSON shown below.
Each element of the response will contain {NUM_FIELDS} fields: {COLUMNS}.
You are given the first row of the table as an example:
{EXAMPLE_ROW}
Do not output any additional text that is not in the following format:
RESPONSE FORMAT:
{RESPONSE_FORMAT} \\n
"""


def run(chunk, conf, ts):
    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    tbl_generated_db = diskcache.Cache(
        f"{working_dir}/local_dbs/tables/generated_tables.db"
    )
    counter = 0
    parser_ins = WikiTableParser()
    tables = []
    keys_recall_scores = []
    keys_precision_scores = []
    keys_f1_scores = []
    non_keys_recall_scores = []
    non_keys_precision_scores = []
    non_keys_f1_scores = []
    recall_scores = []
    precision_scores = []
    f1_scores = []
    rel_nk_acc_scores = []
    os.makedirs(f"{working_dir}/llm_tbls", exist_ok=True)
    for key, value in {k: v for d in chunk.tolist() for k, v in d.items()}.items():
        cfg = json.loads(value)
        tbl_path = f'{working_dir}/tbls/{cfg["page_id"]}_{cfg["table_idx"]}.csv'
        if not os.path.isfile(tbl_path):
            continue
        df = pd.read_csv(tbl_path)
        article_name = cfg["article_name"]
        title_prompt = (
            TITLE_PROMPT.format(
                ARTICLE_NAME=cfg["article_name"],
                DATA_SAMPLE=get_sample(df, parser_ins.try_cast),
                TABLE_COLUMNS=cfg["columns"],
            )
            .strip()
            .strip('"')
        )
        title_response = get_llm_response(
            prompt_string=title_prompt, model=conf["title_and_key_model"]
        )

        uniqueness = ", ".join(
            [f"{k} ({'unique' if df[k].is_unique else 'not-unique'})" for k in df]
        )

        response_format = "|".join([f'"<{k}>"' for k in df.columns.tolist()])

        key_prompt = KEY_PROMPT.format(
            ARTICLE_NAME=article_name,
            TABLE_TITLE=title_response,
            DATA_SAMPLE=df.sample(n=3, random_state=1).to_dict("list").__str__(),
            TABLE_COLUMNS=uniqueness,
        )
        key_response = get_llm_response(
            prompt_string=key_prompt, model=conf["title_and_key_model"]
        )
        key_match = re.search(r"'(.+)'", key_response) if key_response else None
        if key_match is None:
            print(f"No key found in the LLM response for {cfg['page_id']}. Skipping.")
            continue
        tbl_key = key_match.group(1)
        cfg["table_key"] = tbl_key

        prompt = TEMPLATE_ROW_EXAMPLE.format(
            NUM_FIELDS=cfg["shape"][1],
            COLUMNS=cfg["columns"],
            TABLE_TITLE=title_response,
            RESPONSE_FORMAT=response_format,
            EXAMPLE_ROW=df.iloc[0].to_dict(),
        )
        response = get_llm_response(
            prompt_string=prompt, model=conf["llm_model"]
        )
        if response is None:
            print(f"LLM response is None for {cfg['page_id']}. Skipping.")
            continue
        try:
            llm_tbl = pd.read_csv(
                StringIO(response), sep="|", names=df.columns.tolist()
            )
        except pd.errors.ParserError as e:
            print(f"Error parsing table for {cfg['page_id']}: {e}")
            continue
        llm_tbl.to_csv(f'{working_dir}/llm_tbls/{cfg["page_id"]}_{cfg["table_idx"]}.csv', index=False)
        kr, kp, kf1, nkr, nkp, nkf1, r, p, f1, rnka, dtype_scores = run_compare(
            fetched_table=llm_tbl,
            gt_table=df.copy(),
            key_column=[tbl_key],
            key_column_type=["text"],
            epsilons=[
                k for k, v in cfg["columns"].items() if v in ["float64", "int64"]
            ],
            columns_dtypes={
                **cfg["columns"],
                **{k: "date" for k in cfg["dates"].keys()},
            },
        )
        print(kr, kp, kf1, nkr, nkp, nkf1, r, p, f1, rnka)

        if None in [kr, kp, kf1, nkr, nkp, nkf1, r, p, f1, rnka]:
            print(f'Skipping table {cfg["page_id"]} due to None values in scores.')
            continue
        score_json = {
            "key_recall": kr,
            "key_precision": kp,
            "key_f1_score": kf1,
            "non_key_recall": nkr,
            "non_key_precision": nkp,
            "non_key_f1_score": nkf1,
            "recall": r,
            "precision": p,
            "f1_score": f1,
            "relative_non_key_accuracy": rnka,
            "dtype_scores": dtype_scores,
        }
        previous_llm_generated = cfg.get("llm_generated", dict())
        # Title/key metadata comes from title_and_key_model, so it is stored under that model
        # (downstream tasks look it up via conf["title_and_key_model"]).
        previous_llm_generated[conf["title_and_key_model"]] = {
            "key": tbl_key,
            "table_title": title_response,
            "shape": list(df.shape),  # shape of the reference table, not of the evaluated model's output
        }
        previous_scores = cfg.get("scores", dict())
        previous_scores[conf["llm_model"]] = score_json
        generated_tbl_data = {
            **cfg,
            **{"llm_generated": previous_llm_generated},
            **{"scores": previous_scores},
        }
        tbl_generated_db.set(key, json.dumps(generated_tbl_data))
        counter += 1
        print(f"Processed {counter} of {chunk.__len__()} tables.")
        tables.append(cfg["page_id"])
        keys_recall_scores.append(kr)
        keys_precision_scores.append(kp)
        keys_f1_scores.append(kf1)
        non_keys_recall_scores.append(nkr)
        non_keys_precision_scores.append(nkp)
        non_keys_f1_scores.append(nkf1)
        recall_scores.append(r)
        precision_scores.append(p)
        f1_scores.append(f1)
        rel_nk_acc_scores.append(rnka)

    res_df = pd.DataFrame(
        [
            tables,
            keys_recall_scores,
            keys_precision_scores,
            keys_f1_scores,
            non_keys_recall_scores,
            non_keys_precision_scores,
            non_keys_f1_scores,
            rel_nk_acc_scores,
            recall_scores,
            precision_scores,
            f1_scores,
        ]
    ).T
    res_df.columns = [
        "Table",
        "Keys_Recall",
        "Keys_Precision",
        "Keys_F1_Score",
        "Non_Keys_Recall",
        "Non_Keys_Precision",
        "Non_Keys_F1_Score",
        "Rel_Non_Keys_Accuracy",
        "Recall",
        "Precision",
        "F1_Score",
    ]

    res_df["Keys_Recall"] = res_df["Keys_Recall"].astype(float).round(4)
    res_df["Keys_Precision"] = res_df["Keys_Precision"].astype(float).round(4)
    res_df["Keys_F1_Score"] = res_df["Keys_F1_Score"].astype(float).round(4)
    res_df["Non_Keys_Recall"] = res_df["Non_Keys_Recall"].astype(float).round(4)
    res_df["Non_Keys_Precision"] = res_df["Non_Keys_Precision"].astype(float).round(4)
    res_df["Non_Keys_F1_Score"] = res_df["Non_Keys_F1_Score"].astype(float).round(4)
    res_df["Rel_Non_Keys_Accuracy"] = (
        res_df["Rel_Non_Keys_Accuracy"].astype(float).round(4)
    )
    res_df["Recall"] = res_df["Recall"].astype(float).round(4)
    res_df["Precision"] = res_df["Precision"].astype(float).round(4)
    res_df["F1_Score"] = res_df["F1_Score"].astype(float).round(4)

    # "Table" holds integer page ids, so it is excluded explicitly from the column means.
    means = pd.DataFrame(["All"] + res_df.drop(columns="Table").mean(axis=0).tolist()).T
    means.columns = res_df.columns
    res_df = pd.concat([res_df, means], axis=0)
    print(res_df.iloc[-1])


def llm_table_generation(conf, ts):
    from numpy import array_split

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    # Input: tables saved by the fetch phase (utils.get_articles_to_parse -> tbl_metadata.db).
    # Output: generated_tables.db, which the evaluation tasks read. A table already in
    # generated_tables.db keeps its stored fields (earlier metadata, scores, tasks); tables
    # that exist only there are processed too.
    fetched = diskcache.Cache(f"{working_dir}/local_dbs/tbl_metadata.db")
    generated = diskcache.Cache(f"{working_dir}/local_dbs/tables/generated_tables.db")
    records = {k: generated[k] for k in generated.iterkeys()}
    for k in fetched.iterkeys():
        if k in records:
            records[k] = json.dumps({**json.loads(fetched[k]), **json.loads(records[k])})
        else:
            records[k] = fetched[k]
    tbls_to_generate = [{k: v} for k, v in records.items()]
    if not tbls_to_generate:
        print("No tables to process: run `python main.py --mode fetch` first.")
        return
    list_divided = array_split(tbls_to_generate, 1)
    for _chunk in list_divided:
        run(_chunk, conf, ts)

