import re
import os
import random
import git
from pandas import isna
import yaml
from utils.utils import get_llm_response
import diskcache
from collections import Counter
working_dir = git.Repo('.', search_parent_directories=True).working_tree_dir

random.seed(0)
choices_cache = diskcache.Cache(f'{working_dir}/local_dbs/cache/choices_cache.db')
prompts_cache = diskcache.Cache(f'{working_dir}/local_dbs/cache/prompts_cache.db')

# Models that refuse tableless closed-book / list-MC probes ("I don't have access
# to the table") instead of guessing from parametric memory. For these, swap in the
# dedicated *_anti_refusal wrappers (prompts.yaml). Keyed per-model so every other
# model keeps its exact original prompt string -> existing cached answers are reused
# untouched; only these models recompute the affected prompts.
_ANTI_REFUSAL_MODELS = ("claude-opus-4-8",)

# Models that answer a tableless closed-book / list-MC probe with a SQL query
# ("SELECT Species FROM ... WHERE `Percent Similarity` = '75%'") instead of the
# recalled values: with the table withheld, the closed-book framing reads as a
# text-to-SQL task. A query shares no tokens with the gold answer, so it scores an
# automatic 0 -- this made Llama-3.3-70B's List-Retrieval closed-book score 329/336
# exact zeros (93% SQL), plus 21-29% of Max/Min and 20% of list-MC. For these
# models swap in the dedicated *_no_sql wrappers (prompts.yaml).
_NO_SQL_MODELS = ("llama",)


def _count_choices(answer, url):
    """Three distinct integer options for a Count question: the answer plus two distractors.
    Distractors start at int(answer/1.5) and int(answer*1.5). Collisions (small answers, e.g.
    answer=1 -> 0, 1, 1) are resolved deterministically: the lower distractor steps down
    (or up once it would go below 0) and the upper distractor steps up until each value is
    non-negative, differs from the answer and from the other distractor. The option order is
    shuffled with a RNG seeded from (url, answer), so it is reproducible and independent of
    call order."""
    answer = int(answer)
    taken = {answer}
    low = max(int(answer / 1.5), 0)
    while low in taken:
        low = low - 1 if low > 0 and (low - 1) not in taken else low + 1
    taken.add(low)
    high = int(answer * 1.5)
    while high in taken:
        high += 1
    choices = [low, answer, high]
    random.Random(f"{url}_{answer}").shuffle(choices)
    return choices


def _load_verbose():
    try:
        with open(f"{working_dir}/config.yaml", "r") as f:
            return bool((yaml.safe_load(f) or {}).get("verbose", False))
    except OSError:
        return False


_VERBOSE = _load_verbose()


def _condition_to_sql(cond):
    """Translate the templated WHERE clause (prompts.yaml `categorical_*` / `numerical_*`) to SQL."""
    m = re.match(r"(?:the )?`(.+?)` column (.*)$", cond.strip(), re.S)
    if not m:
        return None
    col, rest = f"`{m.group(1)}`", m.group(2)
    if rest.startswith("does not equal '") and rest.endswith("'"):
        return f"{col} <> '{rest[16:-1]}'"
    if rest.startswith("equals '") and rest.endswith("'"):
        return f"{col} = '{rest[8:-1]}'"
    if rest.startswith("is either '") and rest.endswith("'"):
        a, _, b = rest[11:-1].partition("' or '")
        return f"{col} IN ('{a}', '{b}')"
    for pat, fmt in ((r"is greater than (.+) inclusive$", "{c} >= {0}"),
                     (r"is less than (.+) inclusive$", "{c} <= {0}"),
                     (r"is between (.+) and (.+) inclusive$", "{c} BETWEEN {0} AND {1}"),
                     (r"equals (.+)$", "{c} = {0}")):
        mm = re.match(pat, rest, re.S)
        if mm:
            return fmt.format(*mm.groups(), c=col)
    return None


def templated_question_to_sql(question, table="tbl"):
    """SQL equivalent of a model-independent templated question (the text before any wrapper).
    Returns None when the question does not match a known template."""
    q = question.strip()
    where = ""
    if " where " in q:
        q, _, cond = q.partition(" where ")
        sql_cond = _condition_to_sql(cond)
        if sql_cond is None:
            return None
        where = f" WHERE {sql_cond}"
    m = re.match(r"Identify the value of the column `(.+?)` where the `(.+?)` column equals '(.*)'$", question.strip(), re.S)
    if m:
        return f"SELECT `{m.group(1)}` FROM {table} WHERE `{m.group(2)}` = '{m.group(3)}'"
    if q == "Count the number of rows":
        return f"SELECT COUNT(*) FROM {table}{where}"
    m = re.match(r"List all values in the `(.+?)` column$", q)
    if m:
        return f"SELECT `{m.group(1)}` FROM {table}{where}"
    m = re.match(r"Name (?:all )?the `(.+?)`(?: values)? with the (highest|lowest) `(.+?)` column$", q)
    if m:
        agg = "MAX" if m.group(2) == "highest" else "MIN"
        if not where:
            return (f"SELECT `{m.group(1)}` FROM {table} "
                    f"WHERE `{m.group(3)}` = (SELECT {agg}(`{m.group(3)}`) FROM {table})")
        cond = where[len(" WHERE "):]
        return (f"SELECT `{m.group(1)}` FROM {table} WHERE {cond} AND "
                f"`{m.group(3)}` = (SELECT {agg}(`{m.group(3)}`) FROM {table} WHERE {cond})")
    return None


def _log_sql(url, question, answer):
    """With `verbose: true` in config.yaml, print the SQL query behind each generated task."""
    if _VERBOSE:
        print(f"[SQL] {url}\n  {templated_question_to_sql(question)};\n  -> reference answer: {answer}")


# Extremum ties: a Min/Max question is kept only if at most MAX_TIED_ENTITIES entities share the
# extreme value and, together, they cover at most MAX_TIED_SHARE of the rows that pass the filter.
# Every tied entity stays in the reference answer. Same limits as new_tables_tasks.py (MAX_TIES, MAX_TIE_SHARE).
MAX_TIED_ENTITIES = 2
MAX_TIED_SHARE = 0.25


def ties_within_limits(answer, n_qualifying):
    """True when the extremum answer is not empty and any tie respects both limits."""
    n = len(answer) if isinstance(answer, (list, tuple, set)) else 1
    if n == 0:
        return False
    if n == 1:
        return True
    return n <= MAX_TIED_ENTITIES and n_qualifying > 0 and n / n_qualifying <= MAX_TIED_SHARE


def has_rephrased_task(resp):
    """True when a rephrase-mode generator result holds at least one accepted (non-rejected) question."""
    if not resp:
        return False
    if 'rephrased' in resp:
        return resp['rephrased'] is not None
    return any(isinstance(v, dict) and v.get('rephrased') is not None for v in resp.values())


def _rephrase(parser_ins, prompts, conf, table_desc, base_question, answer):
    """Rephrase the model-independent templated question (never a model-specific wrapper),
    given the table title, the equivalent SQL query and the reference result. Returns None when the
    rephrasing model answers REJECT (the question does not make sense in context) or the rephrasing
    drops a filter value of the template. Callers skip a rejected question: it is not stored and does
    not count toward the generation quota."""
    raw = get_llm_response(
        prompt_string=prompts['rephrasing'].format(
            TABLE_TITLE=table_desc, TEMPLATED_QUESTION=base_question,
            SQL_QUERY=templated_question_to_sql(base_question) or "(not available)", QUERY_RESULT=answer),
        model=conf["rephrase_model"],
    )
    if raw is None or str(raw).strip().upper().startswith("REJECT"):
        return None
    text = str(raw).strip()
    if not _preserves_filter_values(base_question, text):
        return None
    return parser_ins.try_cast(text)


# A quoted template value starts after a space (or at the start) and ends at a quote followed by a
# space, punctuation or the end, so apostrophes inside a value ("Cote d'Ivoire") do not split it.
_QUOTED_VALUE_RE = re.compile(r"(?:^|(?<=\s))'(.+?)'(?=\s|$|[,.?;:)])")
# Numerical thresholds are inserted unquoted after these template words.
_NUMERIC_VALUE_RE = re.compile(r"\b(?:than|between|and|equals)\s+(-?\d[\d,]*(?:\.\d+)?)\b")
_ANY_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _as_number(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _preserves_filter_values(base_question, text):
    """True when every filter value of the templated question appears in the rephrased text:
    quoted values as case-insensitive substrings, numerical thresholds as equal numbers
    (so 1000, 1,000 and 1000.0 all match; a number spelled out in words does not)."""
    lowered = text.lower()
    if any(v.lower() not in lowered for v in _QUOTED_VALUE_RE.findall(base_question)):
        return False
    # Numbers inside quoted values are already covered above.
    unquoted = _QUOTED_VALUE_RE.sub("''", base_question)
    found = {_as_number(n) for n in _ANY_NUMBER_RE.findall(text)}
    return all(_as_number(n) in found for n in _NUMERIC_VALUE_RE.findall(unquoted))


def _is_anti_refusal_model(model):
    return any(m in str(model).lower() for m in _ANTI_REFUSAL_MODELS)


def _is_no_sql_model(model):
    return any(m in str(model).lower() for m in _NO_SQL_MODELS)


def _variant_suffix(model):
    """Prompt-variant suffix for ``model``, or '' for the base prompts. The tiers
    are mutually exclusive; anti-refusal wins if a model ever matches both. Every
    suffix returned here MUST have a matching wrapper key in prompts.yaml for each
    base key passed to _wrapper_key, and _wrapper_key/_pc_key must always agree --
    if they disagree, one model's prompt gets cached under another's sub-key."""
    if _is_anti_refusal_model(model):
        return "_anti_refusal"
    if _is_no_sql_model(model):
        return "_no_sql"
    return ""


def _wrapper_key(base_key, model):
    """Return the variant of ``base_key`` for models needing a reworded prompt
    (anti-refusal / no-SQL), else the base key unchanged (so cached prompts for
    other models stay valid)."""
    return f"{base_key}{_variant_suffix(model)}"


def _ob_key(base_key, model):
    """Open-book wrapper key. Only the no-SQL tier has open-book variants (Llama answers
    numerical List open-book prompts with a SQL / tool call); every other model, the
    anti-refusal tier included, keeps the base wrapper."""
    return f"{base_key}_no_sql" if _is_no_sql_model(model) else base_key


def _pc_key(subkey, model):
    """Per-URL prompts_cache sub-key. For models on a variant tier the closed-book /
    list-MC prompts differ, so they live under a SEPARATE ``*_anti_refusal`` /
    ``*_no_sql`` sub-key -- the shared base sub-key (and every other model's cached
    prompt+answer) is left untouched, and only these prompts are rebuilt+recomputed."""
    return f"{subkey}{_variant_suffix(model)}"

# K/N logging for List Retrieval — used to compute the LR random-baseline F1
LR_KN_LOG_PATH = f'{working_dir}/llm_generation/lr_kn_log.csv'
if not os.path.exists(LR_KN_LOG_PATH):
    with open(LR_KN_LOG_PATH, 'w') as _f:
        _f.write('url,bd,K,N,K_over_N\n')


def _log_lr_kn(url, bd, K, N):
    """Append one row per LR question's (K, N) for downstream chance analysis."""
    if N == 0:
        return
    with open(LR_KN_LOG_PATH, 'a') as _f:
        _f.write(f'{url},{bd},{K},{N},{K / N:.6f}\n')


# Run-of-runs random-baseline simulation for List Retrieval.
#
# We collect every LR question encountered during the pipeline as a
# (url, bd, answer_value, options) tuple in LR_QUESTIONS. At interpreter
# shutdown we simulate the LR task LR_CHANCE_NUM_RUNS times:
#
#   for each of LR_CHANCE_NUM_RUNS runs:
#       for each LR question (Q questions in total):
#           n ~ Uniform{0, 1, ..., |options|}
#           sampled = random sample of n options (no replacement)
#           f1_q = F1(answer_value, sampled)
#       run_avg = mean of the Q f1_q values
#   final estimate = mean of the LR_CHANCE_NUM_RUNS run_avg values
#
# No LLM is invoked. The result and the question count are written to
# lr_chance_summary.txt and printed at shutdown.
LR_CHANCE_NUM_RUNS = 1000
LR_CHANCE_SUMMARY_PATH = f'{working_dir}/llm_generation/lr_chance_summary.txt'
LR_QUESTIONS = []  # list of (url, bd, tuple(answer_value), tuple(options))


def _record_lr_question(url, bd, answer_value, options):
    """Collect one LR question for the end-of-run chance simulation."""
    if not options:
        return
    LR_QUESTIONS.append((url, bd, tuple(answer_value), tuple(options)))


def simulate_lr_chance_f1(n_runs=LR_CHANCE_NUM_RUNS, verbose=True):
    """Run the run-of-runs random-baseline simulation and return the mean.

    Returns a dict with keys: num_questions, num_runs, mean, std, run_means.
    """
    q = len(LR_QUESTIONS)
    if q == 0:
        if verbose:
            print('\n[LR chance simulation] no LR questions recorded; nothing to do')
        return None

    run_means = []
    for _ in range(n_runs):
        run_f1_sum = 0.0
        for (_url, _bd, answer_value, options) in LR_QUESTIONS:
            n = random.randint(0, len(options))            # inclusive
            sampled = random.sample(options, n)
            run_f1_sum += f1_score_sets(answer_value, sampled)[-1]
        run_means.append(run_f1_sum / q)

    grand_mean = sum(run_means) / n_runs
    variance = sum((m - grand_mean) ** 2 for m in run_means) / n_runs
    std = variance ** 0.5

    with open(LR_CHANCE_SUMMARY_PATH, 'w') as f:
        f.write(f'NUMBER_OF_QUESTIONS = {q}\n')
        f.write(f'NUMBER_OF_RUNS      = {n_runs}\n')
        f.write(f'MEAN_OF_RUN_MEANS   = {grand_mean:.6f}\n')
        f.write(f'STD_OF_RUN_MEANS    = {std:.6f}\n')
        f.write(f'MIN_RUN_MEAN        = {min(run_means):.6f}\n')
        f.write(f'MAX_RUN_MEAN        = {max(run_means):.6f}\n')

    if verbose:
        print('\n=== LR random-baseline simulation ===')
        print(f'  NUMBER_OF_QUESTIONS : {q}')
        print(f'  NUMBER_OF_RUNS      : {n_runs}')
        print(f'  mean of run-means   : {grand_mean:.4f}')
        print(f'  std  of run-means   : {std:.4f}')
        print(f'  range of run-means  : [{min(run_means):.4f}, {max(run_means):.4f}]')
        print(f'  summary written to  : {LR_CHANCE_SUMMARY_PATH}')

    return {
        'num_questions': q,
        'num_runs':      n_runs,
        'mean':          grand_mean,
        'std':           std,
        'run_means':     run_means,
    }


# Automatically run the simulation when the process exits, so the user does
# not need to modify list_retrieval.py.
import atexit
atexit.register(simulate_lr_chance_f1)

def f1_score_sets(set_a, set_b):
    """
    set_a: ground truth set
    set_b: predicted set
    Returns (precision, recall, f1)
    """
    a = set(set_a)
    b = set(set_b)

    tp = len(a & b)  # intersection
    fp = len(b - a)  # predicted but not in truth
    fn = len(a - b)  # in truth but not predicted

    precision = tp / (tp + fp) if (tp + fp) else 1.0  # if b empty: define as 1 if both empty else 0 handled below
    recall = tp / (tp + fn) if (tp + fn) else 1.0  # if a empty

    # More explicit empty-set handling:
    if len(a) == 0 and len(b) == 0:
        return 1.0, 1.0, 1.0
    if len(b) == 0 and len(a) != 0:
        return 0.0, 0.0, 0.0

    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1

def _parse_list_response(raw, parser_ins):
    """Take the model's final line, split it on commas, THEN cast each element.

    Casting the whole response first is wrong: try_cast strips commas and spaces to
    attempt an int cast (wikiparser.py), so an all-numeric list collapses into a
    single number ('4, 9' -> 49). ``.split(',')`` then raises AttributeError on the
    int and the answer is discarded as [] -> F1 0. That made every LR question with
    an integer key column unscoreable for every model, no matter how right the
    answer was. Split first, cast per element.

    Using the LAST non-empty line (not the whole response) matters for models that
    narrate before answering despite the plain-answer instruction (observed on
    Qwen3.8): a leading sentence would otherwise get split into the item list too,
    corrupting precision. Verified against real cached responses across all three
    book types for both a verbose and a non-verbose model: closed_book F1 0.164 ->
    0.203 for the verbose model (matching the non-verbose model's 0.205, unchanged),
    with no regression anywhere else.
    """
    if raw is None:
        return []
    lines = [l for l in str(raw).splitlines() if l.strip()]
    tail = lines[-1] if lines else str(raw)
    return [parser_ins.try_cast(k) for k in tail.split(',')]


def _match_extreme(raw, cast_response, answer_value, parser_ins):
    """True if a Min/Max response matches one of ``answer_value``'s (possibly
    tied) values -- exactly, or via its raw text's last non-empty line.

    Some models narrate before answering despite the plain-answer instruction
    (observed on Qwen3.8 with hf_disable_thinking: true -- suppressing <think>
    doesn't stop it reasoning in the visible answer for comparison tasks), so
    the real final answer ends up on its own last line after prose. Checking
    the FULL raw text for any candidate value is unsafe: closed-book guesses
    often name the correct value while reasoning, then talk themselves into a
    DIFFERENT final answer -- empirically 149/1810 Qwen3.8 Min/Max responses do
    exactly this, so crediting any-substring-match would score them as correct
    when the model's actual answer was wrong. Only the last line is treated as
    the model's answer.
    """
    gold_list = answer_value if isinstance(answer_value, list) else [answer_value]
    if cast_response in gold_list:
        return True
    lines = [l.strip() for l in str(raw).splitlines() if l.strip()]
    if not lines:
        return False
    return parser_ins.try_cast(lines[-1]) in gold_list


def _match_exact(raw, cast_response, answer_value, parser_ins):
    """Same last-line fallback as ``_match_extreme``, for Count's scalar exact-match
    scoring (a single count value, not a possibly-tied list). See its docstring for
    why the LAST line specifically -- verified against real cached Count closed_book
    responses: a verbose model's effective accuracy rose from 15.5% (as scored,
    penalized for showing work) to 21.8%, matching a non-verbose model's 20.7% on the
    identical questions, confirming this was a scoring artifact, not a capability gap.
    """
    if str(cast_response) == str(answer_value) or cast_response == answer_value:
        return True
    lines = [l.strip() for l in str(raw).splitlines() if l.strip()]
    if not lines:
        return False
    last = parser_ins.try_cast(lines[-1])
    return str(last) == str(answer_value) or last == answer_value


def prompt_generation(
        table_desc, col, key, key_value, real_value, df, parser_ins, model, instruction,url, rephrase=False
):
    def get_choices(_df, _answer_value, _desired_column):
        if f'{url}_{_desired_column}_{_answer_value}_single' in choices_cache:
            cached_choices = choices_cache[f'{url}_{_desired_column}_{_answer_value}_single']
            return {
                "CHOICE_1": str(cached_choices[0]),
                "CHOICE_2": str(cached_choices[1]),
                "CHOICE_3": str(cached_choices[2]),
            }
        unique_choices = set(_df[_desired_column].dropna().tolist()).difference({_answer_value})
        sorted_choices = sorted(list(unique_choices))
        random_two_choices = random.sample(sorted_choices, 2) + [_answer_value]

        random.shuffle(random_two_choices)
        choices_cache[f'{url}_{_desired_column}_{_answer_value}_single'] = random_two_choices
        return {
            "CHOICE_1": str(random_two_choices[0]),
            "CHOICE_2": str(random_two_choices[1]),
            "CHOICE_3": str(random_two_choices[2]),
        }

    from utils.utils import get_llm_response

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    with open(f"{working_dir}/config.yaml", "r") as f:
        conf = yaml.safe_load(f)
    based_prompt = (
        prompts["single_value"]
        .format(DESIRED_COLUMN=col, KEY_COLUMN=key, KEY_VALUE=key_value)
        .strip()
    )
    prompt_cache = prompts_cache.get(url, {})
    _log_sql(url, based_prompt, real_value)
    # Closed book

    closed_book_prompt = (
        prompts[_wrapper_key("closed_book_wrapper", model)]
        .format(
            TABLE_TITLE=table_desc,
            QUESTION=based_prompt,
            INSTRUCTION=prompts[instruction],
            PRIMARY_KEY_COLUMN=key,
        )
        .strip()
    )

    if _pc_key('single_value_closed_book', model) in prompt_cache:
        closed_book_prompt = prompt_cache[_pc_key('single_value_closed_book', model)]['q']
        real_value = prompt_cache[_pc_key('single_value_closed_book', model)]['a']
    else:
        print("Caching prompt")
        prompt_cache[_pc_key('single_value_closed_book', model)] = {'q': closed_book_prompt, 'a': real_value}

    if not rephrase:
        _closed_book_raw = get_llm_response(
            prompt_string=closed_book_prompt,
            model=model,
        )
        closed_book_response = parser_ins.try_cast(_closed_book_raw)
    else:
        closed_book_response = _rephrase(parser_ins, prompts, conf, table_desc, based_prompt, real_value)
        if closed_book_response is None:
            return None  # rejected: not stored, not counted
        prompts_cache[url] = prompt_cache
        return {
            'rephrased': closed_book_response,
            'answer': str(real_value),
            'options': get_choices(_df=df, _answer_value=real_value, _desired_column=col,)
        }


    # Multiple choices
    multiple_choices_single_value_prompt = (
        prompts["multiple_choice_wrapper"]
        .format(
            TABLE_TITLE=table_desc,
            QUESTION=based_prompt,
            INSTRUCTION=prompts[instruction],
            PRIMARY_KEY_COLUMN=key,
            **get_choices(_df=df, _answer_value=real_value, _desired_column=col,),
        )
        .strip()
    )

    if 'single_value_multiple_choices' in prompt_cache:
        multiple_choices_single_value_prompt = prompt_cache['single_value_multiple_choices']['q']
        real_value = prompt_cache['single_value_multiple_choices']['a']
    else:
        print("Caching prompt")
        prompt_cache['single_value_multiple_choices'] = {'q': multiple_choices_single_value_prompt, 'a': real_value}

    _multiple_choices_raw = get_llm_response(
        prompt_string=multiple_choices_single_value_prompt,
        model=model,
        answer=real_value,
    )
    multiple_choices_response = parser_ins.try_cast(_multiple_choices_raw)

    # Open book
    open_book_prompt = prompts["open_book_wrapper"].format(
        TABLE_TITLE=table_desc,
        QUESTION=based_prompt,
        INSTRUCTION=prompts[instruction],
        FULL_CSV_TABLE=df.to_csv(index=False),
    )

    if 'single_value_open_book' in prompt_cache:
        open_book_prompt = prompt_cache['single_value_open_book']['q']
        real_value = prompt_cache['single_value_open_book']['a']
    else:
        print("Caching prompt")
        prompt_cache['single_value_open_book'] = {'q': open_book_prompt, 'a': real_value}

    _open_book_raw = get_llm_response(
        prompt_string=open_book_prompt,
        model=model,
    )
    open_book_response = parser_ins.try_cast(_open_book_raw)

    # Open book multiple choices
    open_book_multiple_choices_prompt = (
        prompts["open_book_multiple_choice_wrapper"]
        .format(
            TABLE_TITLE=table_desc,
            QUESTION=based_prompt,
            INSTRUCTION=prompts[instruction],
            FULL_CSV_TABLE=df.to_csv(index=False),
            **get_choices(_df=df, _answer_value=real_value, _desired_column=col),
        )
        .strip()
    )

    if 'single_value_open_book_multiple_choices' in prompt_cache:
        open_book_multiple_choices_prompt = prompt_cache['single_value_open_book_multiple_choices']['q']
        real_value = prompt_cache['single_value_open_book_multiple_choices']['a']
    else:
        print("Caching prompt")
        prompt_cache['single_value_open_book_multiple_choices'] = {'q': open_book_multiple_choices_prompt, 'a': real_value}

    _open_book_mc_raw = get_llm_response(
        prompt_string=open_book_multiple_choices_prompt,
        model=model,
        answer=real_value,
    )
    open_book_mc_response = parser_ins.try_cast(_open_book_mc_raw)

    prompts_cache[url] = prompt_cache
    return {
        "closed_book": _match_exact(_closed_book_raw, closed_book_response, real_value, parser_ins),
        "multiple_choices": _match_exact(_multiple_choices_raw, multiple_choices_response, real_value, parser_ins),
        "open_book": _match_exact(_open_book_raw, open_book_response, real_value, parser_ins),
        "open_book_multiple_choices": _match_exact(_open_book_mc_raw, open_book_mc_response, real_value, parser_ins),
    }


def prompt_generation_list_categorical(
        table_desc,
        col,
        col_value_1,
        col_value_2,
        real_value_1,
        real_value_2,
        df,
        parser_ins,
        model,
        instruction,
        pk_column,
        url,
        rephrase=False,
):
    def get_choices(_answer_value, _df, _pk_column):
        cache_key = f'{url}_{_answer_value}_list_categorical'
        if cache_key in choices_cache:
            cached_choices = choices_cache[cache_key]
            _log_lr_kn(url=url, bd=bd,
                       K=len(_answer_value), N=len(cached_choices))
            _record_lr_question(url=url, bd=bd,
                                answer_value=_answer_value,
                                options=cached_choices)
            return {
                "CHOICES_LIST": cached_choices,
            }
        choices = random.choices([k for k in _df[_pk_column].tolist() if k not in _answer_value],
                                 k=len(_answer_value)) + _answer_value
        random.shuffle(choices)
        choices_cache[cache_key] = choices
        _log_lr_kn(url=url, bd=bd, K=len(_answer_value), N=len(choices))
        _record_lr_question(url=url, bd=bd,
                            answer_value=_answer_value,
                            options=choices)
        return {
            "CHOICES_LIST": choices,
        }



    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    with open(f"{working_dir}/config.yaml", "r") as f:
        conf = yaml.safe_load(f)
    based_prompt = prompts["list_value"].format(KEY_COLUMN=pk_column).strip()
    response_dict = {}
    prompt_cache = prompts_cache.get(url, {})
    for bd in ["categorical_equals",
               # "categorical_not_equals",
               "categorical_in"]:
        response_dict[bd] = {}
        _based_prompt = (
                based_prompt
                + " "
                + prompts[bd]
                .format(
            COLUMN=col,
            DESIRED_COLUMN=col,
            DESIRED_VALUE=col_value_1,
            CHOICE_1=col_value_1,
            CHOICE_2=col_value_2,
        )
                .strip()
        )

        if bd == "categorical_equals":
            answer_value = real_value_1
        elif bd == "categorical_not_equals":
            answer_value = df[df[col] != col_value_1][pk_column].tolist()
        elif bd == "categorical_in":
            answer_value = df[df[col].isin([col_value_1, col_value_2])][pk_column].tolist()
        _log_sql(url, _based_prompt, answer_value)
        # Closed book
        closed_book_prompt = (
            prompts[_wrapper_key("closed_book_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if _pc_key(f'list_categorical_{bd}_closed_book', model) in prompt_cache:
            closed_book_prompt = prompt_cache[_pc_key(f'list_categorical_{bd}_closed_book', model)]['q']
            answer_value = prompt_cache[_pc_key(f'list_categorical_{bd}_closed_book', model)]['a']
        else:
            print("Caching prompt")
            prompt_cache[_pc_key(f'list_categorical_{bd}_closed_book', model)] = {'q': closed_book_prompt, 'a': answer_value}

        if not rephrase:
            closed_book_response = _parse_list_response(
                get_llm_response(
                    prompt_string=closed_book_prompt,
                    model=model,
                ),
                parser_ins,
            )
        else:
            closed_book_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)
            if closed_book_response is None:
                continue  # rejected: try the next variant
            prompts_cache[url] = prompt_cache
            return {
                'rephrased': closed_book_response,
                'answer': answer_value,
                'options': get_choices(_answer_value=answer_value, _df=df, _pk_column=pk_column)
            }

        # Multiple choices
        multiple_choices_single_value_prompt = (
            prompts[_wrapper_key("list_retrieval_multiple_choices_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                **get_choices(_answer_value=answer_value, _df=df, _pk_column=pk_column),
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if _pc_key(f'list_categorical_{bd}_multiple_choices', model) in prompt_cache:
            multiple_choices_single_value_prompt = prompt_cache[_pc_key(f'list_categorical_{bd}_multiple_choices', model)]['q']
            answer_value = prompt_cache[_pc_key(f'list_categorical_{bd}_multiple_choices', model)]['a']
        else:
            print("Caching prompt")
            prompt_cache[_pc_key(f'list_categorical_{bd}_multiple_choices', model)] = {'q': multiple_choices_single_value_prompt, 'a': answer_value}

        multiple_choices_response = _parse_list_response(
            get_llm_response(
                prompt_string=multiple_choices_single_value_prompt,
                model=model,
                answer=answer_value,
            ),
            parser_ins,
        )

        # Open book
        open_book_prompt = prompts["open_book_wrapper"].format(
            TABLE_TITLE=table_desc,
            QUESTION=_based_prompt,
            INSTRUCTION=prompts[instruction],
            FULL_CSV_TABLE=df.to_csv(index=False),
        )

        if f'list_categorical_{bd}_open_book' in prompt_cache:
            open_book_prompt = prompt_cache[f'list_categorical_{bd}_open_book']['q']
            answer_value = prompt_cache[f'list_categorical_{bd}_open_book']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'list_categorical_{bd}_open_book'] = {'q': open_book_prompt, 'a': answer_value}

        open_book_response = _parse_list_response(
            get_llm_response(
                prompt_string=open_book_prompt,
                model=model,
            ),
            parser_ins,
        )

        # Open book multiple choices
        open_book_multiple_choices_prompt = (
            prompts["open_book_list_retrieval_multiple_choices_wrapper"]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                FULL_CSV_TABLE=df.to_csv(index=False),
                **get_choices(_answer_value=answer_value, _df=df, _pk_column=pk_column),
            )
            .strip()
        )

        if f'list_categorical_{bd}_open_book_multiple_choices' in prompt_cache:
            open_book_multiple_choices_prompt = prompt_cache[f'list_categorical_{bd}_open_book_multiple_choices']['q']
            answer_value = prompt_cache[f'list_categorical_{bd}_open_book_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'list_categorical_{bd}_open_book_multiple_choices'] = {'q': open_book_multiple_choices_prompt, 'a': answer_value}

        open_book_mc_response = _parse_list_response(
            get_llm_response(
                prompt_string=open_book_multiple_choices_prompt,
                model=model,
                answer=answer_value,
            ),
            parser_ins,
        )

        response_dict[bd] = {
            "closed_book": f1_score_sets(answer_value, closed_book_response)[-1],
            "multiple_choices": f1_score_sets(answer_value, multiple_choices_response)[-1],
            "open_book": f1_score_sets(answer_value, open_book_response)[-1],
            "open_book_multiple_choices": f1_score_sets(answer_value, open_book_mc_response)[-1],
        }

    prompts_cache[url] = prompt_cache
    return response_dict


def prompt_generation_list_numerical(
        table_desc,
        col,
        df,
        parser_ins,
        model,
        instruction,
        pk_column,
        url,
        variants,
):
    """Numerical-constraint List Retrieval (=, >=, <=, between); templated question
    (no LLM rephrasing). ``variants`` comes from list_numeric.build_list_numeric:
    {bd: {'format_args': {...}, 'answer': [...]}}. Returns {bd: {setting: F1}} and, for
    inspection, nothing else -- scoring is identical to the categorical List task."""
    try:
        from llm_generation import list_numeric as _ln
    except ImportError:
        import list_numeric as _ln

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    based_prompt = prompts["list_value"].format(KEY_COLUMN=pk_column).strip()
    prompt_cache = prompts_cache.get(url, {})
    response_dict = {}

    for bd, spec in variants.items():
        answer_value = spec["answer"]
        _based_prompt = (
            based_prompt + " "
            + prompts[bd].format(COLUMN=col, COMPARISON_COLUMN=col, **spec["format_args"]).strip()
        )
        _log_sql(url, _based_prompt, answer_value)

        # Distractors: persisted so every model sees the identical option list.
        ckey = f"{url}_{col}_{bd}_list_numerical"
        if ckey in choices_cache:
            choices = choices_cache[ckey]
        else:
            choices = _ln.make_distractors(df, pk_column, answer_value, random.Random(ckey))
            choices_cache[ckey] = choices
        _log_lr_kn(url=url, bd=bd, K=len(answer_value), N=len(choices))
        _record_lr_question(url=url, bd=bd, answer_value=answer_value, options=choices)

        prompts_by_setting = {
            "closed_book": prompts[_wrapper_key("closed_book_wrapper", model)].format(
                TABLE_TITLE=table_desc, QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction], PRIMARY_KEY_COLUMN=pk_column).strip(),
            "multiple_choices": prompts[_wrapper_key("list_retrieval_multiple_choices_wrapper", model)].format(
                TABLE_TITLE=table_desc, QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction], CHOICES_LIST=choices,
                PRIMARY_KEY_COLUMN=pk_column).strip(),
            "open_book": prompts[_ob_key("open_book_wrapper", model)].format(
                TABLE_TITLE=table_desc, QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction], FULL_CSV_TABLE=df.to_csv(index=False)),
            "open_book_multiple_choices": prompts[_ob_key("open_book_list_retrieval_multiple_choices_wrapper", model)].format(
                TABLE_TITLE=table_desc, QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction], FULL_CSV_TABLE=df.to_csv(index=False),
                CHOICES_LIST=choices).strip(),
        }
        scores = {}
        for setting, prompt in prompts_by_setting.items():
            pk = f"list_numerical_{col}_{bd}_{setting}"
            if setting in ("closed_book", "multiple_choices") or _is_no_sql_model(model):
                pk = _pc_key(pk, model)
            prompt_cache[pk] = {"q": prompt, "a": answer_value}
            raw = get_llm_response(
                prompt_string=prompt, model=model,
            )
            scores[setting] = f1_score_sets(answer_value, _parse_list_response(raw, parser_ins))[-1]
        response_dict[bd] = scores

    prompts_cache[url] = prompt_cache
    return response_dict


def prompt_generation_count_categorical(
        table_desc,
        col,
        col_value_1,
        col_value_2,
        real_value_1,
        real_value_2,
        df,
        parser_ins,
        model,
        instruction,
        pk_column,
        url,
        rephrase=False,
):
    def get_choices(_answer_value):
        if f'{url}_{_answer_value}_count_categorical' in choices_cache and len(set(choices_cache[f'{url}_{_answer_value}_count_categorical'])) == 3:
            cached_choices = choices_cache[f'{url}_{_answer_value}_count_categorical']
            return {
                "CHOICE_1": str(cached_choices[0]),
                "CHOICE_2": str(cached_choices[1]),
                "CHOICE_3": str(cached_choices[2]),
            }
        choices = _count_choices(_answer_value, url)
        choices_cache[f'{url}_{_answer_value}_count_categorical'] = choices
        return {
            "CHOICE_1": str(choices[0]),
            "CHOICE_2": str(choices[1]),
            "CHOICE_3": str(choices[2]),
        }

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    with open(f"{working_dir}/config.yaml", "r") as f:
        conf = yaml.safe_load(f)
    based_prompt = prompts["count_rows"].strip()
    response_dict = {}
    prompt_cache = prompts_cache.get(url,{})
    for bd in ["categorical_equals", "categorical_not_equals", "categorical_in"]:
        response_dict[bd] = {}
        _based_prompt = (
                based_prompt
                + " "
                + prompts[bd]
                .format(
            COLUMN=col,
            DESIRED_COLUMN=col,
            DESIRED_VALUE=col_value_1,
            CHOICE_1=col_value_1,
            CHOICE_2=col_value_2,
        )
                .strip()
        )

        if bd == "categorical_equals":
            answer_value = real_value_1
        elif bd == "categorical_not_equals":
            answer_value = len(df[df[col] != col_value_1])
        elif bd == "categorical_in":
            answer_value = real_value_1 + real_value_2
        _log_sql(url, _based_prompt, answer_value)
        # Closed book
        closed_book_prompt = (
            prompts[_wrapper_key("closed_book_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if _pc_key(f'count_categorical_{bd}_closed_book', model) in prompt_cache:
            closed_book_prompt = prompt_cache[_pc_key(f'count_categorical_{bd}_closed_book', model)]['q']
            answer_value = prompt_cache[_pc_key(f'count_categorical_{bd}_closed_book', model)]['a']
        else:
            print("Caching prompt")
            prompt_cache[_pc_key(f'count_categorical_{bd}_closed_book', model)] = {'q': closed_book_prompt, 'a': answer_value}


        if not rephrase:
            _closed_book_raw = get_llm_response(
                prompt_string=closed_book_prompt,
                model=model,
            )
            closed_book_response = parser_ins.try_cast(_closed_book_raw)
        if rephrase:
            closed_book_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)
            if closed_book_response is None:
                continue  # rejected: not stored, not counted
            response_dict[bd] = {
                'rephrased': closed_book_response,
                'answer': answer_value,
                'options': get_choices(_answer_value=answer_value)
            }
            continue

        # Multiple choices
        multiple_choices_single_value_prompt = (
            prompts["multiple_choice_wrapper"]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                **get_choices(_answer_value=answer_value),
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if f'count_categorical_{bd}_multiple_choices' in prompt_cache:
            multiple_choices_single_value_prompt = prompt_cache[f'count_categorical_{bd}_multiple_choices']['q']
            answer_value = prompt_cache[f'count_categorical_{bd}_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'count_categorical_{bd}_multiple_choices'] = {'q': multiple_choices_single_value_prompt, 'a': answer_value}

        if not rephrase:
            _multiple_choices_raw = get_llm_response(
                prompt_string=multiple_choices_single_value_prompt,
                model=model,
                answer=answer_value,
            )
            multiple_choices_response = parser_ins.try_cast(_multiple_choices_raw)
        if rephrase:
            multiple_choices_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)
        # Open book
        open_book_prompt = prompts["open_book_wrapper"].format(
            TABLE_TITLE=table_desc,
            QUESTION=_based_prompt,
            INSTRUCTION=prompts[instruction],
            FULL_CSV_TABLE=df.to_csv(index=False),
        )

        if f'count_categorical_{bd}_open_book' in prompt_cache:
            open_book_prompt = prompt_cache[f'count_categorical_{bd}_open_book']['q']
            answer_value = prompt_cache[f'count_categorical_{bd}_open_book']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'count_categorical_{bd}_open_book'] = {'q': open_book_prompt, 'a': answer_value}

        if not rephrase:
            _open_book_raw = get_llm_response(
                prompt_string=open_book_prompt,
                model=model,
            )
            open_book_response = parser_ins.try_cast(_open_book_raw)

            # Open book multiple choices
            open_book_multiple_choices_prompt = (
                prompts["open_book_multiple_choice_wrapper"]
                .format(
                    TABLE_TITLE=table_desc,
                    QUESTION=_based_prompt,
                    INSTRUCTION=prompts[instruction],
                    FULL_CSV_TABLE=df.to_csv(index=False),
                    **get_choices(_answer_value=answer_value),
                )
                .strip()
            )

            if f'count_categorical_{bd}_open_book_multiple_choices' in prompt_cache:
                open_book_multiple_choices_prompt = prompt_cache[f'count_categorical_{bd}_open_book_multiple_choices']['q']
                answer_value = prompt_cache[f'count_categorical_{bd}_open_book_multiple_choices']['a']
            else:
                print("Caching prompt")
                prompt_cache[f'count_categorical_{bd}_open_book_multiple_choices'] = {'q': open_book_multiple_choices_prompt, 'a': answer_value}

            _open_book_mc_raw = get_llm_response(
                prompt_string=open_book_multiple_choices_prompt,
                model=model,
                answer=answer_value,
            )
            open_book_mc_response = parser_ins.try_cast(_open_book_mc_raw)

        if not rephrase:
            response_dict[bd] = {
                "closed_book": _match_exact(_closed_book_raw, closed_book_response, answer_value, parser_ins),
                "multiple_choices": _match_exact(_multiple_choices_raw, multiple_choices_response, answer_value, parser_ins),
                "open_book": _match_exact(_open_book_raw, open_book_response, answer_value, parser_ins),
                "open_book_multiple_choices": _match_exact(_open_book_mc_raw, open_book_mc_response, answer_value, parser_ins),
            }
        else:
            response_dict[bd] = {
                "closed_book": closed_book_response,
                "multiple_choices": multiple_choices_response,
                "open_book": open_book_prompt,
                "answer": answer_value,
                'raw':
                    {
                        'closed_book': closed_book_prompt,
                        'multiple_choices': multiple_choices_single_value_prompt,
                        'open_book': open_book_prompt,
                    }
            }
    prompts_cache[url] = prompt_cache
    return response_dict


def prompt_generation_count_numerical(
        table_desc,
        col,
        threshold,
        lower_threshold,
        upper_threshold,
        df,
        parser_ins,
        model,
        instruction,
        pk_column,
        url,
        rephrase=False
):
    def get_choices(_answer_value):
        if f'{url}_{_answer_value}_count_numerical' in choices_cache and len(set(choices_cache[f'{url}_{_answer_value}_count_numerical'])) == 3:
            cached_choices = choices_cache[f'{url}_{_answer_value}_count_numerical']
            return {
                "CHOICE_1": cached_choices[0],
                "CHOICE_2": cached_choices[1],
                "CHOICE_3": cached_choices[2],
            }
        choices = _count_choices(_answer_value, url)
        choices_cache[f'{url}_{_answer_value}_count_numerical'] = choices
        return {
            "CHOICE_1": choices[0],
            "CHOICE_2": choices[1],
            "CHOICE_3": choices[2],
        }

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    with open(f"{working_dir}/config.yaml", "r") as f:
        conf = yaml.safe_load(f)
    based_prompt = prompts["count_rows"].strip()
    response_dict = {}
    prompt_cache = prompts_cache.get(url, {})
    equals_value, equals_answer = Counter(df[col].dropna()).most_common()[0]
    for bd in ["numerical_greater_than", "numerical_less_than", "numerical_between", "numerical_equals"]:
        response_dict[bd] = {}
        _based_prompt = (
                based_prompt
                + " "
                + prompts[bd]
                .format(
            COLUMN=col,
            COMPARISON_COLUMN=col,
            THRESHOLD=threshold,
            LOWER_THRESHOLD=lower_threshold,
            UPPER_THRESHOLD=upper_threshold,
            VALUE=equals_value,
        )
                .strip()
        )

        if bd == "numerical_greater_than":
            answer_value = len(df[df[col] >= threshold])
        elif bd == "numerical_less_than":
            answer_value = len(df[df[col] <= threshold])
        elif bd == "numerical_between":
            answer_value = int(
                df[col]
                .between(lower_threshold, upper_threshold, inclusive="both")
                .sum()
            )
        elif bd == "numerical_equals":
            answer_value = equals_answer
        _log_sql(url, _based_prompt, answer_value)
        # Closed book
        closed_book_prompt = (
            prompts[_wrapper_key("closed_book_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if _pc_key(f'count_numerical_{bd}_closed_book', model) in prompt_cache:
            closed_book_prompt = prompt_cache[_pc_key(f'count_numerical_{bd}_closed_book', model)]['q']
            answer_value = prompt_cache[_pc_key(f'count_numerical_{bd}_closed_book', model)]['a']
        else:
            print("Caching prompt")
            prompt_cache[_pc_key(f'count_numerical_{bd}_closed_book', model)] = {'q': closed_book_prompt, 'a': answer_value}

        if not rephrase:
            _closed_book_raw = get_llm_response(
                prompt_string=closed_book_prompt,
                model=model,
            )
            closed_book_response = parser_ins.try_cast(_closed_book_raw)
        else:
            closed_book_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)
            if closed_book_response is None:
                continue  # rejected: not stored, not counted
            response_dict[bd] = {
                'rephrased' :closed_book_response,
                'answer': answer_value,
                'options': get_choices(_answer_value=answer_value)
            }
            continue

        # Multiple choices
        multiple_choices_single_value_prompt = (
            prompts["multiple_choice_wrapper"]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                **get_choices(_answer_value=answer_value),
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if f'count_numerical_{bd}_multiple_choices' in prompt_cache:
            multiple_choices_single_value_prompt = prompt_cache[f'count_numerical_{bd}_multiple_choices']['q']
            answer_value = prompt_cache[f'count_numerical_{bd}_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'count_numerical_{bd}_multiple_choices'] = {'q': multiple_choices_single_value_prompt, 'a': answer_value}

        if not rephrase:
            _multiple_choices_raw = get_llm_response(
                prompt_string=multiple_choices_single_value_prompt,
                model=model,
                answer=answer_value,
            )
            multiple_choices_response = parser_ins.try_cast(_multiple_choices_raw)
        else:
            multiple_choices_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)

        # Open book
        open_book_prompt = prompts["open_book_wrapper"].format(
            TABLE_TITLE=table_desc,
            QUESTION=_based_prompt,
            INSTRUCTION=prompts[instruction],
            FULL_CSV_TABLE=df.to_csv(index=True),
        )

        if f'count_numerical_{bd}_open_book' in prompt_cache:
            open_book_prompt = prompt_cache[f'count_numerical_{bd}_open_book']['q']
            answer_value = prompt_cache[f'count_numerical_{bd}_open_book']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'count_numerical_{bd}_open_book'] = {'q': open_book_prompt, 'a': answer_value}

        if not rephrase:
            _open_book_raw = get_llm_response(
                prompt_string=open_book_prompt,
                model=model,
            )
            open_book_response = parser_ins.try_cast(_open_book_raw)

            # Open book multiple choices
            open_book_multiple_choices_prompt = (
                prompts["open_book_multiple_choice_wrapper"]
                .format(
                    TABLE_TITLE=table_desc,
                    QUESTION=_based_prompt,
                    INSTRUCTION=prompts[instruction],
                    FULL_CSV_TABLE=df.to_csv(index=True),
                    **get_choices(_answer_value=answer_value),
                )
                .strip()
            )

            if f'count_numerical_{bd}_open_book_multiple_choices' in prompt_cache:
                open_book_multiple_choices_prompt = prompt_cache[f'count_numerical_{bd}_open_book_multiple_choices']['q']
                answer_value = prompt_cache[f'count_numerical_{bd}_open_book_multiple_choices']['a']
            else:
                print("Caching prompt")
                prompt_cache[f'count_numerical_{bd}_open_book_multiple_choices'] = {'q': open_book_multiple_choices_prompt, 'a': answer_value}

            _open_book_mc_raw = get_llm_response(
                prompt_string=open_book_multiple_choices_prompt,
                model=model,
                answer=answer_value,
            )
            open_book_mc_response = parser_ins.try_cast(_open_book_mc_raw)

        if not rephrase:
            response_dict[bd] = {
                "closed_book": _match_exact(_closed_book_raw, closed_book_response, answer_value, parser_ins),
                "multiple_choices": _match_exact(_multiple_choices_raw, multiple_choices_response, answer_value, parser_ins),
                "open_book": _match_exact(_open_book_raw, open_book_response, answer_value, parser_ins),
                "open_book_multiple_choices": _match_exact(_open_book_mc_raw, open_book_mc_response, answer_value, parser_ins),
            }
        else:
            response_dict[bd] = {
                "closed_book": closed_book_response,
                "multiple_choices": multiple_choices_response,
                "open_book": open_book_prompt,
                "answer": answer_value
            }
    prompts_cache[url] = prompt_cache
    return response_dict


def prompt_generation_max_categorical(
        table_desc,
        comparable_col,
        categorical_col,
        cat_col_value_1,
        cat_col_value_2,
        key_column,
        real_value_1,
        real_value_2,
        df,
        parser_ins,
        model,
        instruction,
        pk_column,
        url,
        rephrase=False
):
    def get_choices(_df, _answer_value, _desired_column):
        cache_key = f'{url}_{_desired_column}_{_answer_value}_max_categorical_list'
        if cache_key in choices_cache:
            return {"CHOICES_LIST": choices_cache[cache_key]}
        pool = [k for k in _df[_desired_column].dropna().tolist() if k not in _answer_value]
        pool = sorted(set(pool))
        choices = random.sample(pool, min(len(_answer_value), len(pool))) + list(_answer_value)
        random.shuffle(choices)
        choices_cache[cache_key] = choices
        return {"CHOICES_LIST": choices}

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    with open(f"{working_dir}/config.yaml", "r") as f:
        conf = yaml.safe_load(f)
    based_prompt = (
        prompts["max_value"]
        .format(
            PRIMARY_COLUMN=key_column,
            COMPARISON_COLUMN=comparable_col,
        )
        .strip()
    )
    response_dict = {}
    prompt_cache = prompts_cache.get(url, {})
    for bd in ["categorical_equals", "categorical_not_equals", "categorical_in"]:
        response_dict[bd] = {}
        _based_prompt = (
                based_prompt
                + " "
                + prompts[bd]
                .format(
            DESIRED_COLUMN=categorical_col,
            DESIRED_VALUE=cat_col_value_1,
            CHOICE_1=cat_col_value_1,
            CHOICE_2=cat_col_value_2,
        )
                .strip()
        )

        if bd == "categorical_equals":
            answer_value = real_value_1
        elif bd == "categorical_not_equals":
            _sub = df[df[categorical_col] != cat_col_value_1]
            max_val = _sub[comparable_col].max()
            answer_value = _sub[_sub[comparable_col] == max_val][key_column].tolist()
        elif bd == "categorical_in":
            _sub = df[df[categorical_col].isin([cat_col_value_1, cat_col_value_2])]
            max_val = _sub[comparable_col].max()
            answer_value = _sub[_sub[comparable_col] == max_val][key_column].tolist()
        if answer_value == []:
            continue
        _qualifying = df[df[categorical_col] == cat_col_value_1] if bd == "categorical_equals" else _sub
        if not ties_within_limits(answer_value, len(_qualifying)):
            continue
        _log_sql(url, _based_prompt, answer_value)
        # Closed book
        closed_book_prompt = (
            prompts[_wrapper_key("closed_book_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if _pc_key(f'max_all_categorical_{bd}_closed_book', model) in prompt_cache:
            closed_book_prompt = prompt_cache[_pc_key(f'max_all_categorical_{bd}_closed_book', model)]['q']
            answer_value = prompt_cache[_pc_key(f'max_all_categorical_{bd}_closed_book', model)]['a']
        else:
            print("Caching prompt")
            prompt_cache[_pc_key(f'max_all_categorical_{bd}_closed_book', model)] = {'q': closed_book_prompt, 'a': answer_value}

        if not rephrase:
            _closed_book_raw = get_llm_response(
                prompt_string=closed_book_prompt,
                model=model,
            )
            closed_book_response = _parse_list_response(_closed_book_raw, parser_ins)
        else:
            closed_book_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)
            if closed_book_response is None:
                continue  # rejected: not stored, not counted
            response_dict[bd] = {
                'rephrased' :closed_book_response,
                'answer': answer_value,
                'options': get_choices(_answer_value=answer_value, _df=df, _desired_column=key_column)
            }
            continue

        # Multiple choices
        multiple_choices_single_value_prompt = (
            prompts[_wrapper_key("list_retrieval_multiple_choices_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                **get_choices(
                    _answer_value=answer_value, _desired_column=key_column, _df=df
                ),
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if f'max_all_categorical_{bd}_multiple_choices' in prompt_cache:
            multiple_choices_single_value_prompt = prompt_cache[f'max_all_categorical_{bd}_multiple_choices']['q']
            answer_value = prompt_cache[f'max_all_categorical_{bd}_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'max_all_categorical_{bd}_multiple_choices'] = {'q': multiple_choices_single_value_prompt, 'a': answer_value}

        if not rephrase:
            _multiple_choices_raw = get_llm_response(
                prompt_string=multiple_choices_single_value_prompt,
                model=model,
                answer=answer_value,
            )
            multiple_choices_response = _parse_list_response(_multiple_choices_raw, parser_ins)
        else:
            multiple_choices_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)

        # Open book
        open_book_prompt = prompts["open_book_wrapper"].format(
            TABLE_TITLE=table_desc,
            QUESTION=_based_prompt,
            INSTRUCTION=prompts[instruction],
            FULL_CSV_TABLE=df.to_csv(index=False),
        )

        if f'max_all_categorical_{bd}_open_book' in prompt_cache:
            open_book_prompt = prompt_cache[f'max_all_categorical_{bd}_open_book']['q']
            answer_value = prompt_cache[f'max_all_categorical_{bd}_open_book']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'max_all_categorical_{bd}_open_book'] = {'q': open_book_prompt, 'a': answer_value}

        _open_book_raw = get_llm_response(
            prompt_string=open_book_prompt,
            model=model,
        )
        open_book_response = _parse_list_response(_open_book_raw, parser_ins)

        # Open book multiple choices
        open_book_multiple_choices_prompt = (
            prompts["open_book_list_retrieval_multiple_choices_wrapper"]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                FULL_CSV_TABLE=df.to_csv(index=False),
                **get_choices(
                    _answer_value=answer_value, _desired_column=key_column, _df=df
                ),
            )
            .strip()
        )

        if f'max_all_categorical_{bd}_open_book_multiple_choices' in prompt_cache:
            open_book_multiple_choices_prompt = prompt_cache[f'max_all_categorical_{bd}_open_book_multiple_choices']['q']
            answer_value = prompt_cache[f'max_all_categorical_{bd}_open_book_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'max_all_categorical_{bd}_open_book_multiple_choices'] = {'q': open_book_multiple_choices_prompt, 'a': answer_value}

        _open_book_mc_raw = get_llm_response(
            prompt_string=open_book_multiple_choices_prompt,
            model=model,
            answer=answer_value,
        )
        open_book_mc_response = _parse_list_response(_open_book_mc_raw, parser_ins)

        if not rephrase:
            response_dict[bd] = {
                "closed_book": f1_score_sets(answer_value, closed_book_response)[-1],
                "multiple_choices": f1_score_sets(answer_value, multiple_choices_response)[-1],
                "open_book": f1_score_sets(answer_value, open_book_response)[-1],
                "open_book_multiple_choices": f1_score_sets(answer_value, open_book_mc_response)[-1],
            }
        else:
            response_dict[bd] = {
                "closed_book": closed_book_response,
                "multiple_choices": multiple_choices_response,
                "open_book": open_book_prompt,
                "answer": answer_value
            }
    prompts_cache[url] = prompt_cache
    return response_dict


def prompt_generation_max_numerical(
        table_desc,
        threshold,
        lower_threshold,
        upper_threshold,
        df,
        parser_ins,
        model,
        instruction,
        pk_column,
        comparable_col_1,
        comparable_col_2,
        url,
        rephrase=False
):
    def get_choices(_df, _answer_value, _desired_column):
        cache_key = f'{url}_{_desired_column}_{_answer_value}_max_numerical_list'
        if cache_key in choices_cache:
            return {"CHOICES_LIST": choices_cache[cache_key]}
        pool = [k for k in _df[_desired_column].dropna().tolist() if k not in _answer_value]
        pool = sorted(set(pool))
        choices = random.sample(pool, min(len(_answer_value), len(pool))) + list(_answer_value)
        random.shuffle(choices)
        choices_cache[cache_key] = choices
        return {"CHOICES_LIST": choices}

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    with open(f"{working_dir}/config.yaml", "r") as f:
        conf = yaml.safe_load(f)
    based_prompt = prompts["max_value"].format(
        COMPARISON_COLUMN=comparable_col_1,
        PRIMARY_COLUMN=pk_column,
    ).strip()
    response_dict = {}
    prompt_cache = prompts_cache.get(url, {})
    equals_value, equals_answer = Counter(df[comparable_col_2].dropna()).most_common()[0]
    for bd in ["numerical_greater_than", "numerical_less_than", "numerical_between", "numerical_equals"]:
        response_dict[bd] = {}
        _based_prompt = (
                based_prompt
                + " "
                + prompts[bd]
                .format(
            COMPARISON_COLUMN=comparable_col_2,
            THRESHOLD=threshold,
            LOWER_THRESHOLD=lower_threshold,
            UPPER_THRESHOLD=upper_threshold,
            VALUE=equals_value,

        )
                .strip()
        )

        if bd == "numerical_greater_than":
            _df = df[df[comparable_col_2] >= threshold]
            max_val = _df[comparable_col_1].max()
            answer_value = _df[_df[comparable_col_1] == max_val][pk_column].tolist()
        elif bd == "numerical_less_than":
            _df = df[df[comparable_col_2] <= threshold]
            max_val = _df[comparable_col_1].max()
            answer_value = _df[_df[comparable_col_1] == max_val][pk_column].tolist()
        elif bd == "numerical_between":
            _df = df[df[comparable_col_2].between(lower_threshold, upper_threshold, inclusive="both")]
            max_val = _df[comparable_col_1].max()
            answer_value = _df[_df[comparable_col_1] == max_val][pk_column].tolist()
        elif bd == "numerical_equals":
            _df = df[df[comparable_col_2] == equals_value]
            max_val = _df[comparable_col_1].max()
            answer_value = _df[_df[comparable_col_1] == max_val][pk_column].tolist()
        if answer_value == []:
            continue
        if not ties_within_limits(answer_value, len(_df)):
            continue
        _log_sql(url, _based_prompt, answer_value)
        # Closed book
        closed_book_prompt = (
            prompts[_wrapper_key("closed_book_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if _pc_key(f'max_all_numerical_{bd}_closed_book', model) in prompt_cache:
            closed_book_prompt = prompt_cache[_pc_key(f'max_all_numerical_{bd}_closed_book', model)]['q']
            answer_value = prompt_cache[_pc_key(f'max_all_numerical_{bd}_closed_book', model)]['a']
        else:
            print("Caching prompt")
            prompt_cache[_pc_key(f'max_all_numerical_{bd}_closed_book', model)] = {'q': closed_book_prompt, 'a': answer_value}

        if not rephrase:
            _closed_book_raw = get_llm_response(
                prompt_string=closed_book_prompt,
                model=model,
            )
            closed_book_response = _parse_list_response(_closed_book_raw, parser_ins)
        else:
            closed_book_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)
            if closed_book_response is None:
                continue  # rejected: not stored, not counted
            response_dict[bd] = {
                'rephrased': closed_book_response,
                'answer': answer_value,
                'options': get_choices(_df=df, _answer_value=answer_value, _desired_column=pk_column)
            }
            continue

        # Multiple choices
        multiple_choices_single_value_prompt = (
            prompts[_wrapper_key("list_retrieval_multiple_choices_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
                **get_choices(_answer_value=answer_value, _df=df, _desired_column=pk_column),
            )
            .strip()
        )

        if f'max_all_numerical_{bd}_multiple_choices' in prompt_cache:
            multiple_choices_single_value_prompt = prompt_cache[f'max_all_numerical_{bd}_multiple_choices']['q']
            answer_value = prompt_cache[f'max_all_numerical_{bd}_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'max_all_numerical_{bd}_multiple_choices'] = {'q': multiple_choices_single_value_prompt, 'a': answer_value}

        _multiple_choices_raw = get_llm_response(
            prompt_string=multiple_choices_single_value_prompt,
            model=model,
            answer=answer_value,
        )
        multiple_choices_response = _parse_list_response(_multiple_choices_raw, parser_ins)

        # Open book
        open_book_prompt = prompts["open_book_wrapper"].format(
            TABLE_TITLE=table_desc,
            QUESTION=_based_prompt,
            INSTRUCTION=prompts[instruction],
            FULL_CSV_TABLE=df.to_csv(index=True),
        )

        if f'max_all_numerical_{bd}_open_book' in prompt_cache:
            open_book_prompt = prompt_cache[f'max_all_numerical_{bd}_open_book']['q']
            answer_value = prompt_cache[f'max_all_numerical_{bd}_open_book']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'max_all_numerical_{bd}_open_book'] = {'q': open_book_prompt, 'a': answer_value}

        _open_book_raw = get_llm_response(
            prompt_string=open_book_prompt,
            model=model,
        )
        open_book_response = _parse_list_response(_open_book_raw, parser_ins)

        # Open book multiple choices
        open_book_multiple_choices_prompt = (
            prompts["open_book_list_retrieval_multiple_choices_wrapper"]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                FULL_CSV_TABLE=df.to_csv(index=True),
                **get_choices(_answer_value=answer_value, _df=df, _desired_column=pk_column),
            )
            .strip()
        )

        if f'max_all_numerical_{bd}_open_book_multiple_choices' in prompt_cache:
            open_book_multiple_choices_prompt = prompt_cache[f'max_all_numerical_{bd}_open_book_multiple_choices']['q']
            answer_value = prompt_cache[f'max_all_numerical_{bd}_open_book_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'max_all_numerical_{bd}_open_book_multiple_choices'] = {'q': open_book_multiple_choices_prompt, 'a': answer_value}

        _open_book_mc_raw = get_llm_response(
            prompt_string=open_book_multiple_choices_prompt,
            model=model,
            answer=answer_value,
        )
        open_book_mc_response = _parse_list_response(_open_book_mc_raw, parser_ins)

        response_dict[bd] = {
            "closed_book": f1_score_sets(answer_value, closed_book_response)[-1],
            "multiple_choices": f1_score_sets(answer_value, multiple_choices_response)[-1],
            "open_book": f1_score_sets(answer_value, open_book_response)[-1],
            "open_book_multiple_choices": f1_score_sets(answer_value, open_book_mc_response)[-1],
        }

    prompts_cache[url] = prompt_cache
    return response_dict





def prompt_generation_min_categorical(
        table_desc,
        comparable_col,
        categorical_col,
        cat_col_value_1,
        cat_col_value_2,
        key_column,
        real_value_1,
        real_value_2,
        df,
        parser_ins,
        model,
        instruction,
        pk_column,
        url,
rephrase=False
):
    def get_choices(_df, _answer_value, _desired_column, url):
        cache_key = f'{url}_{_desired_column}_{_answer_value}_min_categorical_list'
        if cache_key in choices_cache:
            return {"CHOICES_LIST": choices_cache[cache_key]}
        pool = [k for k in _df[_desired_column].dropna().tolist() if k not in _answer_value]
        pool = sorted(set(pool))
        choices = random.sample(pool, min(len(_answer_value), len(pool))) + list(_answer_value)
        random.shuffle(choices)
        choices_cache[cache_key] = choices
        return {"CHOICES_LIST": choices}

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    with open(f"{working_dir}/config.yaml", "r") as f:
        conf = yaml.safe_load(f)
    based_prompt = (
        prompts["min_value"]
        .format(
            PRIMARY_COLUMN=key_column,
            COMPARISON_COLUMN=comparable_col,
        )
        .strip()
    )
    response_dict = {}
    prompt_cache = prompts_cache.get(url, {})
    for bd in ["categorical_equals", "categorical_not_equals", "categorical_in"]:
        response_dict[bd] = {}
        _based_prompt = (
                based_prompt
                + " "
                + prompts[bd]
                .format(
            DESIRED_COLUMN=categorical_col,
            DESIRED_VALUE=cat_col_value_1,
            CHOICE_1=cat_col_value_1,
            CHOICE_2=cat_col_value_2,
        )
                .strip()
        )

        if bd == "categorical_equals":
            answer_value = real_value_1
        elif bd == "categorical_not_equals":
            _sub = df[df[categorical_col] != cat_col_value_1]
            min_val = _sub[comparable_col].min()
            answer_value = _sub[_sub[comparable_col] == min_val][key_column].tolist()
        elif bd == "categorical_in":
            _sub = df[df[categorical_col].isin([cat_col_value_1, cat_col_value_2])]
            min_val = _sub[comparable_col].min()
            answer_value = _sub[_sub[comparable_col] == min_val][key_column].tolist()
        _qualifying = df[df[categorical_col] == cat_col_value_1] if bd == "categorical_equals" else _sub
        if not ties_within_limits(answer_value, len(_qualifying)):
            continue
        _log_sql(url, _based_prompt, answer_value)
        # Closed book
        closed_book_prompt = (
            prompts[_wrapper_key("closed_book_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if _pc_key(f'min_all_categorical_{bd}_closed_book', model) in prompt_cache:
            closed_book_prompt = prompt_cache[_pc_key(f'min_all_categorical_{bd}_closed_book', model)]['q']
            answer_value = prompt_cache[_pc_key(f'min_all_categorical_{bd}_closed_book', model)]['a']
        else:
            print("Caching prompt")
            prompt_cache[_pc_key(f'min_all_categorical_{bd}_closed_book', model)] = {'q': closed_book_prompt, 'a': answer_value}

        if not rephrase:
            _closed_book_raw = get_llm_response(
                prompt_string=closed_book_prompt,
                model=model,
            )
            closed_book_response = _parse_list_response(_closed_book_raw, parser_ins)
        else:
            closed_book_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)
            if closed_book_response is None:
                continue  # rejected: not stored, not counted
            response_dict[bd] = {
                'rephrased': closed_book_response,
                'answer': answer_value,
                'options': get_choices(_df=df, _answer_value=answer_value, _desired_column=key_column, url=url)
            }
            continue


        # Multiple choices
        multiple_choices_single_value_prompt = (
            prompts[_wrapper_key("list_retrieval_multiple_choices_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                **get_choices(
                    _answer_value=answer_value, _desired_column=key_column, _df=df, url=url
                ),
                PRIMARY_KEY_COLUMN=pk_column,

            )
            .strip()
        )

        if f'min_all_categorical_{bd}_multiple_choices' in prompt_cache:
            multiple_choices_single_value_prompt = prompt_cache[f'min_all_categorical_{bd}_multiple_choices']['q']
            answer_value = prompt_cache[f'min_all_categorical_{bd}_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'min_all_categorical_{bd}_multiple_choices'] = {'q': multiple_choices_single_value_prompt, 'a': answer_value}

        _multiple_choices_raw = get_llm_response(
            prompt_string=multiple_choices_single_value_prompt,
            model=model,
            answer=answer_value,
        )
        multiple_choices_response = _parse_list_response(_multiple_choices_raw, parser_ins)

        # Open book
        open_book_prompt = prompts["open_book_wrapper"].format(
            TABLE_TITLE=table_desc,
            QUESTION=_based_prompt,
            INSTRUCTION=prompts[instruction],
            FULL_CSV_TABLE=df.to_csv(index=False),
        )

        if f'min_all_categorical_{bd}_open_book' in prompt_cache:
            open_book_prompt = prompt_cache[f'min_all_categorical_{bd}_open_book']['q']
            answer_value = prompt_cache[f'min_all_categorical_{bd}_open_book']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'min_all_categorical_{bd}_open_book'] = {'q': open_book_prompt, 'a': answer_value}

        _open_book_raw = get_llm_response(
            prompt_string=open_book_prompt,
            model=model,
        )
        open_book_response = _parse_list_response(_open_book_raw, parser_ins)

        # Open book multiple choices
        open_book_multiple_choices_prompt = (
            prompts["open_book_list_retrieval_multiple_choices_wrapper"]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                FULL_CSV_TABLE=df.to_csv(index=False),
                **get_choices(
                    _answer_value=answer_value, _desired_column=key_column, _df=df, url=url
                ),
            )
            .strip()
        )

        if f'min_all_categorical_{bd}_open_book_multiple_choices' in prompt_cache:
            open_book_multiple_choices_prompt = prompt_cache[f'min_all_categorical_{bd}_open_book_multiple_choices']['q']
            answer_value = prompt_cache[f'min_all_categorical_{bd}_open_book_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'min_all_categorical_{bd}_open_book_multiple_choices'] = {'q': open_book_multiple_choices_prompt, 'a': answer_value}

        _open_book_mc_raw = get_llm_response(
            prompt_string=open_book_multiple_choices_prompt,
            model=model,
            answer=answer_value,
        )
        open_book_mc_response = _parse_list_response(_open_book_mc_raw, parser_ins)

        response_dict[bd] = {
            "closed_book": f1_score_sets(answer_value, closed_book_response)[-1],
            "multiple_choices": f1_score_sets(answer_value, multiple_choices_response)[-1],
            "open_book": f1_score_sets(answer_value, open_book_response)[-1],
            "open_book_multiple_choices": f1_score_sets(answer_value, open_book_mc_response)[-1],
        }

    prompts_cache[url] = prompt_cache
    return response_dict


def prompt_generation_min_numerical(
        table_desc,
        threshold,
        lower_threshold,
        upper_threshold,
        df,
        parser_ins,
        model,
        instruction,
        pk_column,
        comparable_col_1,
        comparable_col_2,
        url,
        rephrase=False
):
    def get_choices(_df, _answer_value, _desired_column):
        cache_key = f'{url}_{_desired_column}_{_answer_value}_min_numerical_list'
        if cache_key in choices_cache:
            return {"CHOICES_LIST": choices_cache[cache_key]}
        pool = [k for k in _df[_desired_column].dropna().tolist() if k not in _answer_value]
        pool = sorted(set(pool))
        choices = random.sample(pool, min(len(_answer_value), len(pool))) + list(_answer_value)
        random.shuffle(choices)
        choices_cache[cache_key] = choices
        return {"CHOICES_LIST": choices}

    working_dir = git.Repo(".", search_parent_directories=True).working_tree_dir
    with open(f"{working_dir}/llm_generation/prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)
    with open(f"{working_dir}/config.yaml", "r") as f:
        conf = yaml.safe_load(f)
    based_prompt = prompts["min_value"].format(
        COMPARISON_COLUMN=comparable_col_1,
        PRIMARY_COLUMN=pk_column,
    ).strip()
    response_dict = {}
    prompt_cache = prompts_cache.get(url, {})
    equals_value, equals_answer = Counter(df[comparable_col_2].dropna()).most_common()[0]
    for bd in ["numerical_greater_than", "numerical_less_than", "numerical_between", "numerical_equals"]:
        response_dict[bd] = {}
        _based_prompt = (
                based_prompt
                + " "
                + prompts[bd]
                .format(
            COMPARISON_COLUMN=comparable_col_2,
            THRESHOLD=threshold,
            LOWER_THRESHOLD=lower_threshold,
            UPPER_THRESHOLD=upper_threshold,
            VALUE=equals_value,
        )
                .strip()
        )

        if bd == "numerical_greater_than":
            _df = df[df[comparable_col_2] >= threshold]
            min_val = _df[comparable_col_1].min()
            answer_value = _df[_df[comparable_col_1] == min_val][pk_column].tolist()
        elif bd == "numerical_less_than":
            _df = df[df[comparable_col_2] <= threshold]
            min_val = _df[comparable_col_1].min()
            answer_value = _df[_df[comparable_col_1] == min_val][pk_column].tolist()
        elif bd == "numerical_between":
            _df = df[df[comparable_col_2].between(lower_threshold, upper_threshold, inclusive="both")]
            min_val = _df[comparable_col_1].min()
            answer_value = _df[_df[comparable_col_1] == min_val][pk_column].tolist()
        elif bd == "numerical_equals":
            _df = df[df[comparable_col_2] == equals_value]
            min_val = _df[comparable_col_1].min()
            answer_value = _df[_df[comparable_col_1] == min_val][pk_column].tolist()
        if answer_value == []:
            continue
        if not ties_within_limits(answer_value, len(_df)):
            continue
        _log_sql(url, _based_prompt, answer_value)
        # Closed book
        closed_book_prompt = (
            prompts[_wrapper_key("closed_book_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
            )
            .strip()
        )

        if _pc_key(f'min_all_numerical_{bd}_closed_book', model) in prompt_cache:
            closed_book_prompt = prompt_cache[_pc_key(f'min_all_numerical_{bd}_closed_book', model)]['q']
            answer_value = prompt_cache[_pc_key(f'min_all_numerical_{bd}_closed_book', model)]['a']
        else:
            print("Caching prompt")
            prompt_cache[_pc_key(f'min_all_numerical_{bd}_closed_book', model)] = {'q': closed_book_prompt, 'a': answer_value}

        if not rephrase:
            _closed_book_raw = get_llm_response(
                prompt_string=closed_book_prompt,
                model=model,
            )
            closed_book_response = _parse_list_response(_closed_book_raw, parser_ins)
        else:
            closed_book_response = _rephrase(parser_ins, prompts, conf, table_desc, _based_prompt, answer_value)
            if closed_book_response is None:
                continue  # rejected: not stored, not counted
            response_dict[bd] = {
                'rephrased': closed_book_response,
                'answer': answer_value,
                'options': get_choices(_df=df, _answer_value=answer_value, _desired_column=pk_column)
            }
            continue

        # Multiple choices
        multiple_choices_single_value_prompt = (
            prompts[_wrapper_key("list_retrieval_multiple_choices_wrapper", model)]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                PRIMARY_KEY_COLUMN=pk_column,
                **get_choices(_answer_value=answer_value, _df=df, _desired_column=pk_column),
            )
            .strip()
        )

        if f'min_all_numerical_{bd}_multiple_choices' in prompt_cache:
            multiple_choices_single_value_prompt = prompt_cache[f'min_all_numerical_{bd}_multiple_choices']['q']
            answer_value = prompt_cache[f'min_all_numerical_{bd}_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'min_all_numerical_{bd}_multiple_choices'] = {'q': multiple_choices_single_value_prompt, 'a': answer_value}

        _multiple_choices_raw = get_llm_response(
            prompt_string=multiple_choices_single_value_prompt,
            model=model,
            answer=answer_value,
        )
        multiple_choices_response = _parse_list_response(_multiple_choices_raw, parser_ins)

        # Open book
        open_book_prompt = prompts["open_book_wrapper"].format(
            TABLE_TITLE=table_desc,
            QUESTION=_based_prompt,
            INSTRUCTION=prompts[instruction],
            FULL_CSV_TABLE=df.to_csv(index=True),
        )

        if f'min_all_numerical_{bd}_open_book' in prompt_cache:
            open_book_prompt = prompt_cache[f'min_all_numerical_{bd}_open_book']['q']
            answer_value = prompt_cache[f'min_all_numerical_{bd}_open_book']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'min_all_numerical_{bd}_open_book'] = {'q': open_book_prompt, 'a': answer_value}

        _open_book_raw = get_llm_response(
            prompt_string=open_book_prompt,
            model=model,
        )
        open_book_response = _parse_list_response(_open_book_raw, parser_ins)

        # Open book multiple choices
        open_book_multiple_choices_prompt = (
            prompts["open_book_list_retrieval_multiple_choices_wrapper"]
            .format(
                TABLE_TITLE=table_desc,
                QUESTION=_based_prompt,
                INSTRUCTION=prompts[instruction],
                FULL_CSV_TABLE=df.to_csv(index=True),
                **get_choices(_answer_value=answer_value, _df=df, _desired_column=pk_column),
            )
            .strip()
        )

        if f'min_all_numerical_{bd}_open_book_multiple_choices' in prompt_cache:
            open_book_multiple_choices_prompt = prompt_cache[f'min_all_numerical_{bd}_open_book_multiple_choices']['q']
            answer_value = prompt_cache[f'min_all_numerical_{bd}_open_book_multiple_choices']['a']
        else:
            print("Caching prompt")
            prompt_cache[f'min_all_numerical_{bd}_open_book_multiple_choices'] = {'q': open_book_multiple_choices_prompt, 'a': answer_value}

        _open_book_mc_raw = get_llm_response(
            prompt_string=open_book_multiple_choices_prompt,
            model=model,
            answer=answer_value,
        )
        open_book_mc_response = _parse_list_response(_open_book_mc_raw, parser_ins)

        response_dict[bd] = {
            "closed_book": f1_score_sets(answer_value, closed_book_response)[-1],
            "multiple_choices": f1_score_sets(answer_value, multiple_choices_response)[-1],
            "open_book": f1_score_sets(answer_value, open_book_response)[-1],
            "open_book_multiple_choices": f1_score_sets(answer_value, open_book_mc_response)[-1],
        }

    prompts_cache[url] = prompt_cache
    return response_dict