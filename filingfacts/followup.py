"""Two follow-up checks: facts against a prose summary, and a second judge."""
import random
import statistics

import numpy as np

from . import checks as val
from . import data
from . import openrouter as llm
from . import textproc as p
from .analysis import coverage_metrics, mean, sample_indices
from .pipeline import Run

SEED = 20261217
TOLERANCE = 0.10
VARIANTS = ["C_noquote", "F_summary"]
JUDGED = ["A_full", "C_facts"]
METRICS = ["core_covered", "detail_correct", "claim_supported"]
STAGES = ["summary", "generation", "evaluation", "second_judge"]
QUOTE_ERROR = "source evidence not found"
USABLE = ["ok", "invalid_json", "truncated"]


def fact_text(facts):
    return p.compact({"facts": facts})


def valid_view(value):
    return (isinstance(value, dict) and type(value.get("view_bps")) is int and -300 <= value["view_bps"] <= 300
            and value.get("confidence") in ["low", "medium", "high"] and isinstance(value.get("summary"), str)
            and isinstance(value.get("limitations"), list) and isinstance(value.get("claims"), list)
            and len(value["claims"]) <= 8
            and all(isinstance(c, dict) and isinstance(c.get("statement"), str) for c in value["claims"]))


class FollowUp(Run):
    """Reuses the published reference points, facts and answers of the main experiment."""

    def __init__(self, folder, limit=None, workers=4):
        super().__init__("main", folder, limit, workers)
        self.published = data.ROOT / "results/main"
        self.facts = data.table(self.published, "facts", "case_id")
        self._cache["reference_points"] = data.table(self.published, "reference_points", "case_id")
        self.by_case = {c["case_id"]: c for c in self.cases}

    def summary_request(self, case, history=()):
        target = p.tokens(fact_text(self.facts[case["case_id"]]["accepted"]))
        text = " ".join(b["text"] for b in self.blocks(case))
        user = data.prompt("summary").format(target=target, metadata=p.compact(data.metadata(case)), filing=text)
        payload = llm.request("astra", data.prompt("summary_system"), user, 12000)
        payload["messages"] += history
        return payload, target

    def summary(self):
        done = self.table("summaries")

        def worker(case):
            payload, target = self.summary_request(case)
            history, attempts = [], []
            for _ in range(2):
                rec = llm.call(payload)
                if rec["status"] not in ["ok", "invalid_json"] or not rec.get("content"):
                    return rec["status"]
                attempts.append(rec["content"].strip())
                length = p.tokens(attempts[-1])
                if len(attempts) == 2 or abs(length - target) <= TOLERANCE * target:
                    break
                history = [{"role": "assistant", "content": attempts[-1]},
                           {"role": "user", "content": data.prompt("summary_revision").format(actual=length,
                                                                                              target=target)}]
                payload, _ = self.summary_request(case, history)
            chosen = min(range(len(attempts)), key=lambda i: (abs(p.tokens(attempts[i]) - target), i))
            length = p.tokens(attempts[chosen])
            self.save("summaries", {"case_id": case["case_id"], "target_tokens": target, "tokens": length,
                                    "within_tolerance": abs(length - target) <= TOLERANCE * target,
                                    "revised": len(attempts) > 1, "chosen_attempt": chosen + 1,
                                    "attempts": attempts, "text": attempts[chosen]})

        self.map("summary", [c for c in self.cases if c["case_id"] not in done], worker)

    def schedule(self):
        rows = [{"job_id": f"{c['case_id']}-{model}-{variant}-{repeat}", "case_id": c["case_id"],
                 "model": model, "variant": variant, "repeat": repeat}
                for c in self.cases for model in data.MODELS for variant in VARIANTS for repeat in [1, 2]]
        random.Random(SEED).shuffle(rows)
        return rows

    def generation(self):
        done = self.table("generation", "job_id")
        summaries = self.table("summaries")

        def worker(job):
            case = self.by_case[job["case_id"]]
            evidence = (fact_text(self.facts[case["case_id"]]["accepted"]) if job["variant"] == "C_noquote"
                        else summaries[case["case_id"]]["text"])
            text = p.case_header(data.header_case(case)) + "\n\nFILING EVIDENCE\n" + evidence
            rec = llm.call(llm.request(job["model"], data.prompt("view_noquote"), text, 5000))
            if rec["status"] not in USABLE:
                return rec["status"]
            valid = rec["status"] == "ok" and valid_view(rec.get("parsed"))
            self.save("generation", {**job, "valid": valid, "answer": rec.get("parsed"), "usage": rec.get("usage"),
                                     "elapsed_seconds": rec.get("elapsed_seconds")})

        self.map("generation", [j for j in self.schedule() if j["job_id"] not in done], worker)

    def second_judge(self):
        answers = data.table(self.published, "generation", "job_id")
        done = self.table("second_judge", "job_id")
        jobs = [{"job_id": f"{cid}-{model}-{variant}-{repeat}", "case_id": cid}
                for cid, c in self.by_case.items() if c["context_control"]
                for model in data.MODELS for variant in JUDGED for repeat in [1, 2]]

        def worker(job):
            case = self.by_case[job["case_id"]]
            answer = answers[job["job_id"]]["answer"]
            targets = val.targets(self.reference(case))
            units, source = val.answer_units(answer), self.blocks(case)
            body = {"metadata": data.metadata(case), "source_blocks": source, "targets": targets,
                    "answer_units": units}

            def attempt(content):
                rec = llm.call(llm.request("gemini", data.prompt("joint"), content, 40000))
                errors = val.score_errors(rec.get("parsed"), targets, units, source)
                broken = [e for e in errors if e != QUOTE_ERROR]
                return rec, errors, broken + ([rec["status"]] if rec["status"] != "ok" else [])

            rec, errors, broken = attempt(body)
            if rec["status"] in USABLE and broken:
                rec, errors, broken = attempt({**body, "previous_output": rec.get("parsed"),
                                               "validation_errors": errors,
                                               "repair_instruction": "Correct schema/IDs/verbatim evidence consistency. "
                                                                     "Do not invent evidence or change rubric."})
            if broken:
                return "; ".join(broken[:3])
            self.save("second_judge", {"job_id": job["job_id"], "evaluation": rec["parsed"],
                                       "unverified_quotes": errors.count(QUOTE_ERROR)})

        self.map("second_judge", [j for j in jobs if j["job_id"] not in done], worker)


def score(reference, evaluation):
    if evaluation is None:
        return {"core_covered": 0.0, "detail_correct": 0.0, "claim_supported": None}
    stats = coverage_metrics(reference, evaluation["evaluations"])
    claims = evaluation["claims"]
    supported = sum(x["verdict"] == "supported" for x in claims) / len(claims) if claims else None
    return {**{k: stats[k] for k in ["core_covered", "detail_correct"]}, "claim_supported": supported}


def interval(values, cases):
    values = np.array(values, dtype=float)
    low, high = np.quantile(values[sample_indices(cases)].mean(axis=1), [.025, .975])
    return {"mean_pp": float(values.mean() * 100), "ci95_pp": [float(low * 100), float(high * 100)]}


def cell_means(rows, metric):
    cells = {}
    for row in rows:
        cells.setdefault((row["case_id"], row["variant"]), []).append(row[metric])
    return {key: mean(values) for key, values in cells.items()}


def summary_comparison(folder, cases, reference):
    summaries = data.table(folder, "summaries", "case_id")
    answers = data.table(folder, "generation", "job_id")
    judgments = data.table(folder, "judgments", "job_id")
    rows = [{**a, **score(reference[a["case_id"]], judgments[j]["evaluation"])} for j, a in answers.items()]
    facts = data.table(data.ROOT / "results/main", "facts", "case_id")
    lengths = {c: s["tokens"] for c, s in summaries.items()}
    out = {"answers": len(rows), "invalid_answers": sum(not r["valid"] for r in rows),
           "summary_tokens": {"median": statistics.median(lengths.values()), "min": min(lengths.values()),
                              "max": max(lengths.values()),
                              "target_median": statistics.median(s["target_tokens"] for s in summaries.values()),
                              "within_10_pct": sum(s["within_tolerance"] for s in summaries.values()),
                              "revised": sum(s["revised"] for s in summaries.values()),
                              "longer_than_facts": sum(
                                  n > p.tokens(fact_text(facts[c]["accepted"])) for c, n in lengths.items())},
           "facts_minus_summary": {}}
    for model in data.MODELS:
        mine = [r for r in rows if r["model"] == model]
        for metric in METRICS:
            means = cell_means(mine, metric)
            usable = [c for c in cases if all(means.get((c["case_id"], v)) is not None for v in VARIANTS)]
            for name, subset in [("all", usable),
                                 ("within_10_pct", [c for c in usable if summaries[c["case_id"]]["within_tolerance"]])]:
                if not subset:
                    continue
                a, b = [[means[c["case_id"], v] for c in subset] for v in VARIANTS]
                out["facts_minus_summary"][f"{model}/{metric}/{name}"] = {
                    "facts_pct": mean(a) * 100, "summary_pct": mean(b) * 100,
                    **interval(np.subtract(a, b), subset), "documents": len(subset)}
    return out


def binary_labels(evaluation, metric):
    if metric == "core_covered":
        return {x["atom_id"]: int(x["core_label"] == "covered") for x in evaluation["evaluations"]}
    return {x["unit_id"]: int(x["verdict"] == "supported") for x in evaluation["claims"]}


def kappa(a, b):
    a, b = np.array(a), np.array(b)
    observed = float((a == b).mean())
    expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return observed, None if abs(1 - expected) < 1e-12 else (observed - expected) / (1 - expected)


def second_judge_comparison(folder, cases, reference):
    second = data.table(folder, "second_judge", "job_id")
    first = data.table(data.ROOT / "results/main", "judgments", "job_id")
    answers = data.table(data.ROOT / "results/main", "generation", "job_id")
    rows = [{**answers[j], "first": first[j]["evaluation"], "second": second[j]["evaluation"]} for j in second]
    out = {"answers": len(rows), "answers_with_unverified_quotes": sum(r["unverified_quotes"] > 0
                                                                       for r in second.values()),
           "unverified_quotes": sum(r["unverified_quotes"] for r in second.values()),
           "agreement": {}, "C_minus_A": {}}
    for metric in ["core_covered", "claim_supported"]:
        a, b = [], []
        for row in rows:
            one, two = binary_labels(row["first"], metric), binary_labels(row["second"], metric)
            a += [one[k] for k in one]
            b += [two[k] for k in one]
        observed, k = kappa(a, b)
        out["agreement"][metric] = {"pairs": len(a), "agreement": observed, "kappa": k,
                                    "yes_first_only": sum(x > y for x, y in zip(a, b)),
                                    "yes_second_only": sum(y > x for x, y in zip(a, b))}
        for model in data.MODELS:
            differences = {}
            for judge in ["first", "second"]:
                means = cell_means([{**r, **score(reference[r["case_id"]], r[judge])}
                                    for r in rows if r["model"] == model], metric)
                complete = [c for c in cases if all((c["case_id"], v) in means for v in JUDGED)]
                differences[judge] = [means[c["case_id"], "C_facts"] - means[c["case_id"], "A_full"]
                                      for c in complete]
            out["C_minus_A"][f"{model}/{metric}"] = {
                "first_judge": interval(differences["first"], complete),
                "second_judge": interval(differences["second"], complete),
                "change": interval(np.subtract(differences["second"], differences["first"]), complete),
                "documents": len(complete)}
    return out


def analyze(folder):
    cases = data.cases("main")
    reference = data.table(data.ROOT / "results/main", "reference_points", "case_id")
    out = {}
    if data.find(folder, "judgments"):
        done = {r["case_id"] for r in data.table(folder, "generation", "job_id").values()}
        out["summary"] = summary_comparison(folder, [c for c in cases if c["case_id"] in done], reference)
    if data.find(folder, "second_judge"):
        out["second_judge"] = second_judge_comparison(folder, cases, reference)
    return out
