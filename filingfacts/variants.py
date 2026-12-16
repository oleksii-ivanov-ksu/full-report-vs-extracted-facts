import hashlib
import random

from . import textproc as p

CONTEXT_CAP = 12000


def _select_under_budget(source, order, prefix, budget):
    chosen = []
    for i in dict.fromkeys(order):
        trial = sorted(chosen + [i])
        if p.tokens(prefix + p.render([source[j] for j in trial])) <= budget:
            chosen = trial
    return chosen


def build(case_id, source, facts, experiment="main", context_control=False):
    fact_text = p.compact({"facts": facts})
    fact_units = [{"unit_id": f"I{i:03d}", "text": p.compact(f)} for i, f in enumerate(facts)]
    fact_ids = {f["source_id"] for f in facts}
    every_id = {b["source_id"] for b in source}
    if experiment == "gold":
        return {"inputs": {"A_full": p.render(source), "C_facts": fact_text},
                "input_units": {"C_facts": fact_units},
                "available_ids": {"A_full": every_id, "C_facts": fact_ids}}

    prefix = fact_text + "\n\nSOURCE CONTEXT\n"
    index = {b["source_id"]: i for i, b in enumerate(source)}
    centers = list(dict.fromkeys(index[f["source_id"]] for f in facts))
    order = centers[:]
    for i in centers:
        order.extend(j for j in [i - 1, i + 1] if 0 <= j < len(source))
    chosen = _select_under_budget(source, order, prefix, CONTEXT_CAP)
    d_text = prefix + p.render([source[i] for i in chosen])
    budget = p.tokens(d_text)
    b_chosen = _select_under_budget(source, p.ranked_blocks(source), "", budget)

    def with_context(selected):
        return fact_units + [{"unit_id": f"I{i + len(facts):03d}", "text": source[j]["text"]}
                             for i, j in enumerate(selected)]

    inputs = {"A_full": p.render(source), "B_passages": p.render([source[i] for i in b_chosen]),
              "C_facts": fact_text, "D_context": d_text}
    units = {"B_passages": [{"unit_id": f"I{i:03d}", "text": source[j]["text"]} for i, j in enumerate(b_chosen)],
             "C_facts": fact_units, "D_context": with_context(chosen)}
    ids = {"A_full": every_id, "B_passages": {source[j]["source_id"] for j in b_chosen}, "C_facts": fact_ids,
           "D_context": fact_ids | {source[j]["source_id"] for j in chosen}}
    if context_control:
        rng = random.Random(int(hashlib.sha256(("random-context20261211|" + case_id).encode()).hexdigest(), 16))
        order = list(range(len(source)))
        rng.shuffle(order)
        e_chosen = _select_under_budget(source, order, prefix, budget)
        inputs["E_random"] = prefix + p.render([source[j] for j in e_chosen])
        units["E_random"] = with_context(e_chosen)
        ids["E_random"] = fact_ids | {source[j]["source_id"] for j in e_chosen}
    return {"inputs": inputs, "input_units": units, "available_ids": ids}
