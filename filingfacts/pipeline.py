from concurrent.futures import ThreadPoolExecutor
import random

from . import checks as val
from . import data
from . import openrouter as llm
from . import textproc as p
from .variants import build

SEEDS = {"main": "main20261211", "gold": 20261215}
STAGES = {"main": ["reference", "extraction", "generation", "evaluation", "inputs"],
          "gold": ["extraction", "reference12", "match", "generation", "evaluation", "inputs"]}


class Run:
    def __init__(self, experiment, folder, limit=None, workers=4):
        self.experiment, self.folder, self.workers = experiment, folder, workers
        self.cases = data.cases(experiment)[:limit]
        self._cache = {}

    def blocks(self, case):
        return data.blocks(self.experiment, case["case_id"])

    def table(self, name, key="case_id"):
        return data.table(self.folder, name, key)

    def save(self, name, row):
        data.append(self.folder, name, row)

    def map(self, stage, jobs, worker):
        print(f"{stage}: {len(jobs)} jobs to do", flush=True)
        failed = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for job, error in zip(jobs, pool.map(worker, jobs)):
                if error:
                    failed.append((job.get("job_id") or job.get("case_id"), error))
                    print(stage, failed[-1][0], error, flush=True)
        if failed:
            raise SystemExit(f"{stage}: {len(failed)} jobs failed; run the same command again to retry them")

    def reference_points(self, table_name):
        done = self.table(table_name)

        def worker(case):
            body = {"metadata": data.metadata(case), "source_blocks": self.blocks(case)}
            source = body["source_blocks"]
            draft = llm.call(llm.request("opus", data.prompt("reference"), body, 16000))
            if draft["status"] != "ok":
                return "draft: " + draft["status"]
            value, open_issues = draft["parsed"], []
            errors = val.reference_errors(value, source)
            if not errors:
                audit = llm.call(llm.request("astra", data.prompt("audit"), {**body, "reference": value}, 6000))
                if audit["status"] != "ok":
                    return "audit: " + audit["status"]
                errors = val.audit_errors(audit["parsed"], value)
            if errors:
                repair = llm.call(llm.request("opus", data.prompt("reference"),
                                              {**body, "previous_reference": value,
                                               "required_source_only_corrections": errors}, 16000))
                if repair["status"] != "ok":
                    return "repair: " + repair["status"]
                value = repair["parsed"]
                errors = val.reference_errors(value, source)
                if errors:
                    if self.experiment == "main":
                        return "points are structurally invalid after one repair"
                    self.save(table_name, {"case_id": case["case_id"], "excluded": errors})
                    return
                audit = llm.call(llm.request("astra", data.prompt("audit"), {**body, "reference": value}, 6000))
                open_issues = val.audit_errors(audit.get("parsed"), value)
            self.save(table_name, {"case_id": case["case_id"], "parents": value["parents"], "open_issues": open_issues})

        self.map(table_name, [c for c in self.cases if c["case_id"] not in done], worker)

    def reference(self, case):
        if self.experiment == "main":
            if "reference_points" not in self._cache:
                self._cache["reference_points"] = self.table("reference_points")
            return self._cache["reference_points"][case["case_id"]]
        parents = []
        for i, e in enumerate(data.human_events()[case["case_id"]], 1):
            rid = f"F{i:02d}"
            quotes = [{"source_id": e["quote_blocks"][0], "text": e["source_quote"][:600]}] if e["quote_located"] else []
            parents.append({"reference_id": rid, "human_event_id": e["event_id"], "human_event_type": e["event_type"],
                            "quote_located": e["quote_located"], "description": e["description"], "materiality": "high",
                            "category": "event", "source_quotes": quotes,
                            "atoms": [{"atom_id": rid + ".a", "kind": "event", "core_statement": e["description"],
                                       "essential_qualifiers": [], "details": []}]})
        return {"parents": parents}

    def extraction(self):
        done = self.table("facts")

        def worker(case):
            source = self.blocks(case)
            body = {"metadata": data.metadata(case), "source_blocks": source}
            rec = llm.call(llm.request("astra", data.prompt("extract"), body, 8000))
            if rec["status"] not in ["ok", "invalid_json", "truncated"]:
                return rec["status"]
            admitted = val.admit_facts(rec.get("parsed"), source)
            if not admitted["accepted"]:
                return "no fact passed the quote check"
            self.save("facts", {"case_id": case["case_id"], **admitted, "usage": rec.get("usage"),
                                "elapsed_seconds": rec.get("elapsed_seconds")})

        self.map("extraction", [c for c in self.cases if c["case_id"] not in done], worker)

    def variants(self, case):
        facts = self.table("facts")[case["case_id"]]["accepted"]
        return build(case["case_id"], self.blocks(case), facts, self.experiment, case.get("context_control", False))

    def schedule(self):
        rows = []
        for case in self.cases:
            for model in data.MODELS:
                for variant in data.VARIANTS[self.experiment]:
                    if variant == "E_random" and not case.get("context_control"):
                        continue
                    for repeat in [1, 2]:
                        rows.append({"job_id": f"{case['case_id']}-{model}-{variant}-{repeat}",
                                     "case_id": case["case_id"], "model": model, "variant": variant, "repeat": repeat})
        random.Random(SEEDS[self.experiment]).shuffle(rows)
        return rows

    def generation(self):
        done = self.table("generation", "job_id")
        by_case = {c["case_id"]: c for c in self.cases}
        inputs = {c["case_id"]: self.variants(c)["inputs"] for c in self.cases}

        def worker(job):
            case = by_case[job["case_id"]]
            text = p.case_header(data.header_case(case)) + "\n\nFILING EVIDENCE\n" + inputs[job["case_id"]][job["variant"]]
            rec = llm.call(llm.request(job["model"], data.prompt("view"), text, 5000))
            if rec["status"] not in ["ok", "invalid_json", "truncated"]:
                return rec["status"]
            valid = rec["status"] == "ok" and val.view_valid(rec.get("parsed"))
            self.save("generation", {**job, "valid": valid, "answer": rec.get("parsed"), "usage": rec.get("usage"),
                                     "elapsed_seconds": rec.get("elapsed_seconds")})

        self.map("generation", [j for j in self.schedule() if j["job_id"] not in done], worker)

    def judge(self, prompt_name, body, units, targets, source, max_tokens):
        note = ("\n\n" + data.prompt("gold_note").strip("\n")) if self.experiment == "gold" else ""
        system = data.prompt(prompt_name) + note
        rec = llm.call(llm.request("astra", system, body, max_tokens))
        if rec["status"] not in ["ok", "invalid_json", "truncated"]:
            return rec, [rec["status"]]
        errors = val.score_errors(rec.get("parsed"), targets, units, source)
        if errors:
            repair = {**body, "previous_output": rec.get("parsed"), "validation_errors": errors}
            if source is not None:
                repair["repair_instruction"] = ("Correct schema/IDs/verbatim evidence consistency. "
                                                "Do not invent evidence or change rubric.")
            rec = llm.call(llm.request("astra", system, repair, max_tokens))
            errors = val.score_errors(rec.get("parsed"), targets, units, source)
        if rec["status"] != "ok":
            errors.append(rec["status"])
        return rec, errors

    def evaluation(self):
        done = self.table("judgments", "job_id")
        answers = self.table("generation", "job_id")
        by_case = {c["case_id"]: c for c in self.cases}
        references = {c["case_id"]: self.reference(c) for c in self.cases}

        def worker(job):
            case = by_case[job["case_id"]]
            answer = answers[job["job_id"]]
            if not answer["valid"]:
                self.save("judgments", {"job_id": job["job_id"], "evaluation": None})
                return
            targets = val.targets(references[job["case_id"]])
            units, source = val.answer_units(answer["answer"]), self.blocks(case)
            body = {"metadata": data.metadata(case), "source_blocks": source, "targets": targets, "answer_units": units}
            rec, errors = self.judge("joint", body, units, targets, source, 18000)
            if errors:
                return "; ".join(errors[:3])
            self.save("judgments", {"job_id": job["job_id"], "evaluation": rec["parsed"]})

        jobs = [j for j in self.schedule() if j["job_id"] in answers and j["job_id"] not in done]
        self.map("evaluation", jobs, worker)

    def inputs(self):
        done = self.table("input_judgments", "job_id")
        jobs = []
        for case in self.cases:
            built = self.variants(case)
            for variant, units in built["input_units"].items():
                job_id = f"{case['case_id']}-{variant}"
                if job_id not in done:
                    jobs.append({"job_id": job_id, "case_id": case["case_id"], "variant": variant,
                                 "units": units, "case": case})
        references = {c["case_id"]: self.reference(c) for c in self.cases}

        def worker(job):
            targets = val.targets(references[job["case_id"]])
            body = {"metadata": data.metadata(job["case"]), "targets": targets, "answer_units": job["units"]}
            rec, errors = self.judge("input", body, job["units"], targets, None, 16000)
            if errors:
                return "; ".join(errors[:3])
            self.save("input_judgments", {"job_id": job["job_id"], "case_id": job["case_id"],
                                          "variant": job["variant"], "evaluation": rec["parsed"]})

        self.map("inputs", jobs, worker)

    def match(self):
        points = self.table("reference12")
        done = self.table("matches")
        events = data.human_events()

        def worker(case):
            cid = case["case_id"]
            rows = [{"event_id": e["event_id"], "description": e["description"], "quote": e["source_quote"][:600]}
                    for e in events[cid]]
            listed = [{"point_id": x["reference_id"], "description": x["description"],
                       "core_statement": x["atoms"][0]["core_statement"], "source_quotes": x["source_quotes"]}
                      for x in points[cid]["parents"]]
            body = {"metadata": data.metadata(case), "HUMAN_EVENTS": rows, "POINTS": listed}
            rec = llm.call(llm.request("astra", data.prompt("match"), body, 12000))
            found = rec.get("parsed", {}).get("events") if isinstance(rec.get("parsed"), dict) else None
            ids, point_ids = [e["event_id"] for e in rows], {x["point_id"] for x in listed}
            ok = rec["status"] == "ok" and isinstance(found, list) and [r.get("event_id") for r in found] == ids and all(
                r.get("label") in ["same", "partial", "none"] and isinstance(r.get("point_ids"), list)
                and set(r["point_ids"]) <= point_ids and (r["label"] == "none") == (not r["point_ids"]) for r in found)
            if not ok:
                return "invalid match output"
            self.save("matches", {"case_id": cid, "events": found})

        todo = [c for c in self.cases
                if "parents" in points.get(c["case_id"], {}) and c["case_id"] not in done]
        self.map("match", todo, worker)

    def stage(self, name):
        if name == "reference":
            self.reference_points("reference_points")
        elif name == "reference12":
            self.reference_points("reference12")
        else:
            getattr(self, name)()
