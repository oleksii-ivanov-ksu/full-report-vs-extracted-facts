#!/usr/bin/env python3
"""Recompute the article numbers from saved results. No model calls."""
import argparse
import json
from pathlib import Path

from filingfacts import analysis, data, followup


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=data.ROOT / "results")
    args = parser.parse_args()
    out = args.run / "tables"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, function in [("main", analysis.main_experiment), ("gold", analysis.gold_experiment)]:
        folder = args.run / name
        if data.find(folder, "judgments"):
            print(f"analysing {folder} ...", flush=True)
            cases = data.cases(name)
            done = {r["case_id"] for r in data.table(folder, "generation", "job_id").values()}
            results[name] = function(folder, [c for c in cases if c["case_id"] in done])
    extra = followup.analyze(args.run / "followup")
    if extra:
        print("analysed the follow-up checks", flush=True)
        results["followup"] = extra
    human = data.ROOT / "results/human_checks"
    if args.run.resolve() == (data.ROOT / "results").resolve():
        print("analysing the human checks ...", flush=True)
        results["judge_validation"] = analysis.judge_validation(args.run / "main", human)
        results["gold_judge_check"] = {name: analysis.gold_judge_check(human, name)
                                       for name in ["other", "exclude", "covered"]}
    for name, value in results.items():
        (out / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("written:", ", ".join(str((out / f"{n}.json").relative_to(args.run)) for n in results))


if __name__ == "__main__":
    main()
