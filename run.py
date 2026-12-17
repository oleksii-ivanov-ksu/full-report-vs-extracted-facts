#!/usr/bin/env python3
"""Run the experiments again through OpenRouter. This spends money."""
import argparse
from pathlib import Path

from filingfacts import data, followup, openrouter
from filingfacts.pipeline import STAGES, Run

FULL_COST_USD = {"main": 1540, "gold": 675, "followup": 720}
ALL_STAGES = {**STAGES, "followup": followup.STAGES}
REUSABLE = {"main": [("reference_points", "reference"), ("facts", "extraction")],
            "gold": [("facts", "extraction"), ("reference12", "reference12"), ("matches", "match")]}


def reuse_published(experiment, run):
    wanted = {c["case_id"] for c in run.cases}
    for table, _ in REUSABLE[experiment]:
        done = run.table(table)
        source = data.table(data.ROOT / "results" / experiment, table, "case_id")
        for case_id, row in source.items():
            if case_id in wanted and case_id not in done:
                run.save(table, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=list(ALL_STAGES))
    parser.add_argument("--run", type=Path, default=data.ROOT / "runs/mine", help="output folder (default runs/mine)")
    parser.add_argument("--limit", type=int, help="only the first N filings")
    parser.add_argument("--stages", nargs="+", help="default: all stages of the experiment, in order")
    parser.add_argument("--reuse", action="store_true", help="take published reference points and facts")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--yes", action="store_true", help="really send the requests")
    args = parser.parse_args()

    stages = args.stages or ALL_STAGES[args.experiment]
    unknown = set(stages) - set(ALL_STAGES[args.experiment])
    if unknown:
        parser.error(f"unknown stages {sorted(unknown)}; choose from {ALL_STAGES[args.experiment]}")
    if args.experiment == "followup":
        run = followup.FollowUp(args.run / "followup", args.limit, args.workers)
        total = len(data.cases("main"))
    else:
        if args.reuse:
            stages = [s for s in stages if s not in [stage for _, stage in REUSABLE[args.experiment]]]
        run = Run(args.experiment, args.run / args.experiment, args.limit, args.workers)
        total = len(data.cases(args.experiment))
    chosen = len(run.cases)

    print(f"experiment: {args.experiment}, filings: {chosen} of {total}, stages: {', '.join(stages)}")
    aliases = ["astra", "opus"] + (["gemini"] if "second_judge" in stages else [])
    print(f"models: {', '.join(openrouter.model_id(a) for a in aliases)}")
    print(f"answers to produce and judge: {len(run.schedule())}")
    print(f"rough cost at list prices: ${FULL_COST_USD[args.experiment] * chosen / total:,.0f} "
          "(all stages; filings differ in size)")
    if not args.yes:
        print("Nothing was sent. Add --yes to run.")
        return
    if args.reuse and args.experiment != "followup":
        reuse_published(args.experiment, run)
    for stage in stages:
        run.stage(stage)
    print(f"done. Now: python analyze.py --run {args.run}")


if __name__ == "__main__":
    main()
