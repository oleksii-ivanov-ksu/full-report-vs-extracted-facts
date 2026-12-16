from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
import random
import re
import statistics
import unicodedata

import numpy as np
from rapidfuzz import fuzz

from . import checks as val
from . import data
from . import textproc as p
from .variants import build

SEED_MAIN, SEED_GOLD, SEED_HUMAN, SEED_CLAIMS, SEED_GOLD_CHECK = 20261211, 20261215, 20261213, 20261215, 20261217
DRAWS = 10000
METRICS = ["core_covered", "detail_correct", "claim_supported", "claim_partial", "supported_and_input_grounded"]


def mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def coverage_metrics(reference, evaluations):
    by_id = {x["atom_id"]: x for x in evaluations}
    points = []
    for parent in reference["parents"]:
        atoms = []
        for atom in parent["atoms"]:
            row = by_id[atom["atom_id"]]
            n = len(row["details"])
            atoms.append({"core_covered": float(row["core_label"] == "covered"),
                          "detail_correct": sum(x["status"] == "correct" for x in row["details"]) / n if n else None})
        points.append({k: mean([a[k] for a in atoms]) for k in atoms[0]})
    return {k: mean([r[k] for r in points]) for k in points[0]}


def sample_indices(cases, repetitions=DRAWS):
    rng = np.random.default_rng(SEED_MAIN)
    result = []
    for sector in sorted({c["sector"] for c in cases}):
        indices = np.array([i for i, c in enumerate(cases) if c["sector"] == sector])
        result.append(rng.choice(indices, size=(repetitions, len(indices)), replace=True))
    return np.concatenate(result, axis=1)


def signflip_pvalue(delta):
    rng = np.random.default_rng(SEED_MAIN)
    observed = abs(float(np.mean(delta)))
    extreme = 0
    for _ in range(100):
        signs = rng.choice([-1, 1], size=(1000, len(delta)))
        extreme += int(np.sum(np.abs((signs * delta).mean(axis=1)) >= observed - 1e-12))
    return (extreme + 1) / 100001


def paired_interval(a, b, by_case):
    ids = sorted(set(a) & set(b))
    delta = np.array([b[c] - a[c] for c in ids])
    lo, hi = np.quantile(delta[sample_indices([by_case[c] for c in ids])].mean(axis=1), [.025, .975])
    return ids, delta, {"mean_pp": float(delta.mean() * 100), "ci95_pp": [float(lo * 100), float(hi * 100)],
                        "documents": len(ids)}


def main_experiment(folder, cases=None):
    cases = cases or data.cases("main")
    by_case = {c["case_id"]: c for c in cases}
    reference = data.table(folder, "reference_points", "case_id")
    facts = data.table(folder, "facts", "case_id")
    answers = data.table(folder, "generation", "job_id")
    judgments = data.table(folder, "judgments", "job_id")
    availability = data.table(folder, "input_judgments", "job_id")
    blocks = {c: data.blocks("main", c) for c in by_case}
    variants = {c: build(c, blocks[c], facts[c]["accepted"], "main", by_case[c]["context_control"]) for c in by_case}

    rows, disputed = [], set()
    for job in answers.values():
        cid, rid, variant = job["case_id"], job["job_id"], job["variant"]
        if not job["valid"]:
            rows.append({**job, **{k: 0.0 for k in METRICS}, "view_bps": None})
            continue
        answer, ev = job["answer"], judgments[rid]["evaluation"]
        stats = coverage_metrics(reference[cid], ev["evaluations"])
        claims = ev["claims"]
        for state in ["supported", "partial"]:
            stats["claim_" + state] = sum(x["verdict"] == state for x in claims) / len(claims) if claims else 0.
        source = {b["source_id"]: b["text"] for b in blocks[cid]}
        evidence, available = variants[cid]["inputs"][variant], variants[cid]["available_ids"][variant]
        support = {x["unit_id"]: x["verdict"] for x in claims}
        grounded = []
        for i, claim in enumerate(answer["claims"]):
            quote, sid = claim["source_quote"], claim["source_id"]
            in_source = bool(quote.strip()) and sid in source and p.norm(quote) in p.norm(source[sid])
            visible = p.evidence_quote_visible(quote, evidence, "D_context" if variant == "E_random" else variant)
            grounded.append(float(support[f"C{i:02d}"] == "supported" and in_source and visible and sid in available))
        stats["supported_and_input_grounded"] = mean(grounded) if grounded else 0.
        if variant != "A_full":
            inp = {x["atom_id"]: x["core_label"]
                   for x in availability[f"{cid}-{variant}"]["evaluation"]["evaluations"]}
            for x in ev["evaluations"]:
                if x["core_label"] == "covered" and inp[x["atom_id"]] != "covered":
                    disputed.add((rid, x["atom_id"]))
        rows.append({**job, **stats, "view_bps": answer["view_bps"]})

    cells = defaultdict(list)
    for r in rows:
        cells[r["model"], r["variant"], r["case_id"]].append(r)
    docs = defaultdict(dict)
    for (model, variant, cid), group in cells.items():
        docs[model, variant][cid] = {**{k: mean([r[k] for r in group]) for k in METRICS},
                                     "views": [r["view_bps"] for r in sorted(group, key=lambda r: r["repeat"])]}

    out = {"answers": len(rows), "invalid_answers": sum(not r["valid"] for r in rows)}
    out["table2_pct"] = {f"{m}/{v}": {k: round(100 * mean([d[k] for d in docs[m, v].values()]), 1) for k in METRICS}
                         for m in data.MODELS for v in data.VARIANTS["main"] if docs[m, v]}
    contrasts = {}
    for m in data.MODELS:
        for earlier, later in combinations(data.VARIANTS["main"], 2):
            if not docs[m, earlier] or not docs[m, later]:
                continue
            for metric in METRICS:
                _, delta, res = paired_interval({c: d[metric] for c, d in docs[m, earlier].items()},
                                                {c: d[metric] for c, d in docs[m, later].items()}, by_case)
                if (earlier, later, metric) == ("A_full", "C_facts", "core_covered"):
                    res["p_signflip"] = signflip_pvalue(delta)
                contrasts[f"{m}/{later} - {earlier}/{metric}"] = res
    out["contrasts"] = contrasts

    stripped = {}
    for m in data.MODELS:
        means = {}
        for v in ["A_full", "C_facts"]:
            per_case = defaultdict(list)
            for r in rows:
                if r["model"] != m or r["variant"] != v:
                    continue
                ev = judgments[r["job_id"]]["evaluation"]["evaluations"]
                per_case[r["case_id"]].append(mean(
                    [float(x["core_label"] == "covered" and (r["job_id"], x["atom_id"]) not in disputed) for x in ev]))
            means[v] = {c: mean(x) for c, x in per_case.items()}
        stripped[m] = paired_interval(means["A_full"], means["C_facts"], by_case)[2]
    out["disputed_pairs"] = {"pairs": len(disputed), "C_minus_A_without_them": stripped}

    out["input_availability_pct"] = {
        v: round(100 * mean([coverage_metrics(reference[r["case_id"]], r["evaluation"]["evaluations"])["core_covered"]
                             for r in availability.values() if r["variant"] == v]), 1)
        for v in ["B_passages", "C_facts", "D_context", "E_random"]
        if any(r["variant"] == v for r in availability.values())}

    sign = lambda x: (x > 0) - (x < 0)
    views = {}
    for m in data.MODELS:
        a, c = docs[m, "A_full"], docs[m, "C_facts"]
        ids = [i for i in sorted(set(a) & set(c)) if None not in a[i]["views"] + c[i]["views"]]
        pairs = [(mean(a[i]["views"]), mean(c[i]["views"])) for i in ids]
        views[m] = {"mean_abs_difference_bps": mean([abs(y - x) for x, y in pairs]),
                    "sign_reversals": sum(sign(x) * sign(y) == -1 for x, y in pairs),
                    "sign_category_changes": sum(sign(x) != sign(y) for x, y in pairs),
                    "repeat_range_bps": {v: mean([abs(d[i]["views"][0] - d[i]["views"][1]) for i in ids])
                                         for v, d in [("A_full", a), ("C_facts", c)]}}
    out["views"] = views

    out["table1_tokens"] = {}
    for v in data.VARIANTS["main"]:
        sizes = [p.tokens(x["inputs"][v]) for x in variants.values() if v in x["inputs"]]
        out["table1_tokens"][v] = {"filings": len(sizes), "median": statistics.median(sizes),
                                   "min": min(sizes), "max": max(sizes)}
    quotes = [f["source_quote"] for row in facts.values() for f in row["accepted"]]
    out["facts"] = {"accepted": len(quotes), "rejected": sum(len(r["rejected"]) for r in facts.values()),
                    "quotes_outside_40_400": sum(not 40 <= len(q) <= 400 for q in quotes)}
    atoms = [a for r in reference.values() for x in r["parents"] for a in x["atoms"]]
    out["reference_points"] = {"points": len(atoms), "details": sum(len(a["details"]) for a in atoms),
                               "points_without_details": sum(not a["details"] for a in atoms)}
    out["table3_tokens_astra"] = token_economy(answers, facts)
    return out


def token_economy(answers, facts, model="astra"):
    prompt = defaultdict(list)
    for r in answers.values():
        if r["model"] == model and r["variant"] in ("A_full", "C_facts"):
            prompt[r["case_id"], r["variant"]].append((r["usage"] or {}).get("prompt_tokens"))
    ids = sorted(c for c, v in prompt if v == "C_facts"
                 and None not in prompt[c, "C_facts"] + prompt[c, "A_full"] and facts[c].get("usage"))
    if not ids:
        return {}
    out = {}
    for uses in [1, 2, 4, 8]:
        full = mean([uses * mean(prompt[c, "A_full"]) for c in ids])
        ours = mean([facts[c]["usage"]["prompt_tokens"] + uses * mean(prompt[c, "C_facts"]) for c in ids])
        out[str(uses)] = {"full_filing": round(full), "extraction_plus_facts": round(ours),
                          "difference_pct": round(100 * (ours / full - 1), 1)}
    return out


def _bootstrap_by_form(d, strata, seed):
    rng = np.random.default_rng(seed)
    idx = {s: np.where(strata == s)[0] for s in np.unique(strata)}
    out = np.empty(DRAWS)
    for i in range(DRAWS):
        parts = [d[rng.choice(ix, size=len(ix), replace=True)] for ix in idx.values()]
        out[i] = np.concatenate(parts).mean()
    return out


def quote_breakdown(cases, events):
    def loose(s):
        return re.sub(r"[^0-9a-z]", "", unicodedata.normalize("NFKD", s).casefold())

    counts = Counter()
    for case_id in cases:
        missing = [e for e in events[case_id] if not e["quote_located"]]
        if not missing:
            continue
        text = loose(" ".join(b["text"] for b in data.blocks("gold", case_id)))
        for event in missing:
            parts = [x for x in re.split(r"\.\.\.|…|\[[^\]]*\]|;\s*\.\.\.", event["source_quote"]) if len(loose(x)) >= 12]
            if parts and all(loose(x) in text for x in parts):
                counts["only_punctuation_or_symbols_differ"] += 1
            elif min([fuzz.partial_ratio(loose(x), text) for x in parts] or [0]) >= 90:
                counts["near_verbatim_90"] += 1
            else:
                counts["assembled_or_paraphrased"] += 1
    return dict(counts)


def gold_experiment(folder, cases=None):
    cases = {c["case_id"]: c for c in (cases or data.cases("gold"))}
    events = data.human_events()
    answers = data.table(folder, "generation", "job_id")
    judgments = data.table(folder, "judgments", "job_id")

    rows = []
    for job in answers.values():
        ev = events[job["case_id"]]
        if job["valid"]:
            evaluation = judgments[job["job_id"]]["evaluation"]
            by_id = {x["atom_id"]: x["core_label"] for x in evaluation["evaluations"]}
            covered = [float(by_id[f"F{i:02d}.a"] == "covered") for i in range(1, len(ev) + 1)]
            claims = evaluation["claims"]
            supported = sum(c["verdict"] == "supported" for c in claims) / len(claims) if claims else 0.0
        else:
            covered, supported = [0.0] * len(ev), 0.0
        rows.append({**job, "covered": covered, "located": [e["quote_located"] for e in ev], "supported": supported})

    def doc_means(key):
        acc = defaultdict(list)
        for r in rows:
            value = key(r)
            if value is not None:
                acc[r["model"], r["variant"], r["case_id"]].append(value)
        return {k: float(np.mean(v)) for k, v in acc.items()}

    def paired(means, model, subset):
        keep = [c for c in sorted(subset) if (model, "C_facts", c) in means and (model, "A_full", c) in means]
        d = np.array([means[model, "C_facts", c] - means[model, "A_full", c] for c in keep]) * 100.0
        return keep, d, np.array([subset[c]["form"] for c in keep])

    def summarize(d, strata, seed):
        lo, hi = np.percentile(_bootstrap_by_form(d, strata, seed), [2.5, 97.5])
        return {"documents": int(len(d)), "mean_pp": float(d.mean()), "ci95_pp": [float(lo), float(hi)],
                "noninferior_5pp": bool(lo > -5.0), "noninferior_3pp": bool(lo > -3.0)}

    coverage = doc_means(lambda r: float(np.mean(r["covered"])))
    located = doc_means(lambda r: float(np.mean([c for c, ok in zip(r["covered"], r["located"]) if ok]))
                        if any(r["located"]) else None)
    support = doc_means(lambda r: r["supported"])
    out = {"answers": len(rows), "invalid_answers": sum(not r["valid"] for r in rows),
           "documents": len(cases), "events": sum(len(events[c]) for c in cases),
           "events_with_located_quote": sum(e["quote_located"] for c in cases for e in events[c]),
           "events_without_located_quote": quote_breakdown(cases, events)}
    out["coverage_pct"] = {f"{m}/{v}": float(np.mean([coverage[m, v, c] for c in cases]) * 100)
                           for m in data.MODELS for v in data.VARIANTS["gold"]}
    for name, table, seed in [("C_minus_A_coverage", coverage, None), ("C_minus_A_located_quotes_only", located, 10),
                              ("C_minus_A_claim_support", support, 20)]:
        out[name] = {}
        for i, m in enumerate(data.MODELS):
            _, d, strata = paired(table, m, cases)
            out[name][m] = summarize(d, strata, SEED_GOLD + (i if seed is None else seed))
    out["C_minus_A_by_form_pp"] = {}
    for form in ["10-K", "10-Q"]:
        subset = {c: v for c, v in cases.items() if v["form"] == form}
        for m in data.MODELS:
            _, d, _ = paired(coverage, m, subset)
            if len(d):
                out["C_minus_A_by_form_pp"][f"{form}/{m}"] = {"documents": len(d), "mean_pp": float(d.mean())}

    damaged = json.loads((data.ROOT / "data/gold/damaged_events.json").read_text(encoding="utf-8"))["events"]
    kept = doc_means(lambda r: float(np.mean([c for c, e in zip(r["covered"], events[r["case_id"]])
                                               if e["event_id"] not in damaged.get(r["case_id"], [])])))
    out["C_minus_A_without_damaged_events"] = {"events_removed": sum(map(len, damaged.values()))}
    for i, m in enumerate(data.MODELS):
        _, d, strata = paired(kept, m, cases)
        out["C_minus_A_without_damaged_events"][m] = summarize(d, strata, SEED_GOLD + i)
    labels = Counter(x["core_label"] for r in data.table(folder, "input_judgments", "job_id").values()
                     for x in r["evaluation"]["evaluations"])
    out["events_present_in_facts"] = {**labels, "events": sum(labels.values())}
    matches = data.table(folder, "matches", "case_id")
    counts = Counter(e["label"] for r in matches.values() for e in r["events"])
    n = sum(counts.values())
    if n:
        out["machine_points_vs_human_events"] = {"documents": len(matches), "events": n,
                                                 **{f"{k}_pct": round(100 * counts[k] / n, 1)
                                                    for k in ["same", "partial", "none"]}}
    return out


def _csv(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _agreement(a, b):
    n = len(a)
    observed = sum(i == j for i, j in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / n**2
    return {"agreement_pct": round(100 * observed, 1), "kappa": round((observed - chance) / (1 - chance), 2)}


def _case_bootstrap(values):
    rng = random.Random(SEED_HUMAN)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(DRAWS))
    return {"mean_pp": 100 * sum(values) / len(values),
            "ci95_pp": [100 * means[int(.025 * DRAWS)], 100 * means[int(.975 * DRAWS)]]}


def judge_validation(folder, human):
    points = _csv(human / "point_labels.csv")
    out = {"point_decisions": len(points)}
    pairs = [("reviewer1", "reviewer2"), ("reviewer1", "judge"), ("reviewer2", "judge")]
    out["table4_covered_vs_rest"] = {f"{a} / {b}": _agreement([r[a] == "covered" for r in points],
                                                             [r[b] == "covered" for r in points]) for a, b in pairs}
    cells = defaultdict(lambda: {"judge": [], "human": []})
    for r in points:
        cell = cells[r["case_id"], r["variant"]]
        cell["judge"].append(r["judge"] == "covered")
        cell["human"].append(((r["reviewer1"] == "covered") + (r["reviewer2"] == "covered")) / 2)
    cases = sorted({c for c, _ in cells})
    rate = lambda c, v, who: sum(cells[c, v][who]) / len(cells[c, v][who])
    bias = {v: [rate(c, v, "judge") - rate(c, v, "human") for c in cases] for v in ("A_full", "C_facts")}
    out["judge_minus_human_coverage"] = {v: _case_bootstrap(x) for v, x in bias.items()}
    out["judge_minus_human_coverage"]["C_minus_A"] = _case_bootstrap(
        [c - a for a, c in zip(bias["A_full"], bias["C_facts"])])
    out["C_minus_A_on_checked_filings"] = {
        who: _case_bootstrap([rate(c, "C_facts", who) - rate(c, "A_full", who) for c in cases])
        for who in ("judge", "human")}

    claims = sorted(_csv(human / "claim_labels.csv"), key=lambda r: r["item"])
    out["claims_supported_vs_rest"] = {
        f"{a} / {b}": _agreement([r[a] == "supported" for r in claims], [r[b] == "supported" for r in claims])
        for a, b in pairs}
    pool = Counter()
    answers = data.table(folder, "generation", "job_id")
    for row in data.table(folder, "judgments", "job_id").values():
        job = answers[row["job_id"]]
        if job["variant"] in ("A_full", "C_facts"):
            for c in row["evaluation"]["claims"]:
                pool[job["variant"], "supported" if c["verdict"] == "supported" else "flagged"] += 1
    strata = defaultdict(list)
    for r in claims:
        strata[r["variant"], r["judge_stratum"]].append(r)
    out["claims_judge_not_fully_supported"] = {
        v: {"flagged": pool[v, "flagged"], "of": pool[v, "flagged"] + pool[v, "supported"],
            "sample_both_reviewers_supported": sum(r["reviewer1"] == r["reviewer2"] == "supported"
                                                   for r in strata[v, "flagged"]),
            "sample_any_reviewer_supported": sum("supported" in (r["reviewer1"], r["reviewer2"])
                                                 for r in strata[v, "flagged"]),
            "sample_size": len(strata[v, "flagged"])} for v in ("A_full", "C_facts")}
    rng = random.Random(SEED_CLAIMS)

    def estimate(who, resample):
        result = {}
        for v in ("A_full", "C_facts"):
            total = pool[v, "supported"] + pool[v, "flagged"]
            value = 0.0
            for s in ("supported", "flagged"):
                rows = strata[v, s]
                if resample:
                    rows = rng.choices(rows, k=len(rows))
                value += pool[v, s] / total * sum(r[who] == "supported" for r in rows) / len(rows)
            result[v] = value
        result["C_minus_A"] = result["C_facts"] - result["A_full"]
        return result

    weighted = {}
    for who in ("judge", "reviewer1", "reviewer2"):
        point = estimate(who, False)
        draws = [estimate(who, True) for _ in range(DRAWS)]
        low = sorted(d["C_minus_A"] for d in draws)
        weighted[who] = {"A_full_pct": round(100 * point["A_full"], 1), "C_facts_pct": round(100 * point["C_facts"], 1),
                         "C_minus_A_pp": round(100 * point["C_minus_A"], 1),
                         "C_minus_A_ci95_pp": [round(100 * low[int(.025 * DRAWS)], 1),
                                               round(100 * low[int(.975 * DRAWS)], 1)]}
    out["fully_supported_share_reweighted"] = weighted
    return out


def _kappa(a, b, w=None):
    a, b = np.asarray(a), np.asarray(b)
    w = np.ones(len(a)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    po = float(w[a == b].sum())
    pe = sum(float(w[a == v].sum()) * float(w[b == v].sum()) for v in set(a) | set(b))
    return {"agreement_pct": round(100 * po, 1), "kappa": round((po - pe) / (1 - pe), 3)}


def gold_judge_check(human, uncertain_as="other"):
    pairs = _csv(human / "gold_judge_check.csv")
    frame = json.loads((human / "gold_judge_check_frame.json").read_text(encoding="utf-8"))
    size = defaultdict(int)
    for d in frame["cases"]:
        for key, n in frame["counts"].get(d, {}).items():
            size[tuple(key.split("|"))] += n
    got = Counter((r["stratum"], r["variant"]) for r in pairs)
    kept = [r for r in pairs if not (uncertain_as == "exclude" and r["author"] == "uncertain")]
    hit = lambda r: r["author"] == "covered" or (uncertain_as == "covered" and r["author"] == "uncertain")
    judge = [r["judge"] == "covered" for r in kept]
    author = [hit(r) for r in kept]
    weights = [size[r["stratum"], r["variant"]] / got[r["stratum"], r["variant"]] for r in kept]
    out = {"decisions": len(kept), "answers_with_decisions": len({r["job_id"] for r in kept}),
           "four_labels": _kappa([r["judge"] for r in pairs], [r["author"] for r in pairs]),
           "covered_vs_rest": _kappa(judge, author), "covered_vs_rest_weighted": _kappa(judge, author, weights),
           "author_labels_by_judge_label": {j: dict(Counter(r["author"] for r in pairs if r["judge"] == j))
                                            for j in sorted({r["judge"] for r in pairs})}}
    rows = defaultdict(list)
    for r in kept:
        rows[r["case_id"]].append(r)
    docs = sorted({r["case_id"] for r in pairs} | set(frame["cases"]))
    total_sampled = Counter((r["stratum"], r["variant"]) for r in kept)

    def bias(chosen):
        sampled, sizes = defaultdict(int), defaultdict(int)
        for d in chosen:
            for key, n in frame["counts"].get(d, {}).items():
                sizes[tuple(key.split("|"))] += n
            for r in rows[d]:
                sampled[r["stratum"], r["variant"]] += 1
        result = {}
        for v in ("A_full", "C_facts"):
            total = sum(n for (_, vv), n in sizes.items() if vv == v)
            covered = sum(n for (s, vv), n in sizes.items() if vv == v and s == "covered")
            estimate = sum(sizes[r["stratum"], v] / sampled[r["stratum"], v]
                           for d in chosen for r in rows[d] if r["variant"] == v and hit(r))
            result[v] = (covered / total * 100, estimate / total * 100)
        return result

    assert total_sampled
    base = bias(docs)
    rng = np.random.default_rng(SEED_GOLD_CHECK)
    boots = [bias(list(rng.choice(docs, size=len(docs), replace=True))) for _ in range(DRAWS)]
    diff = lambda x: (x["C_facts"][1] - x["C_facts"][0]) - (x["A_full"][1] - x["A_full"][0])
    values = np.array([diff(x) for x in boots])
    out["author_minus_judge_coverage_pp"] = {v: base[v][1] - base[v][0] for v in base}
    out["bias_difference_C_minus_A_pp"] = {"mean": float(diff(base)), "ci95": [float(np.percentile(values, 2.5)),
                                                                               float(np.percentile(values, 97.5))]}
    return out
