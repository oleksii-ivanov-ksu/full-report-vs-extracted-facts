#!/usr/bin/env python3
"""Run the experiments again through OpenRouter. This spends money."""
import argparse
from pathlib import Path

from filingfacts import data, openrouter
from filingfacts.pipeline import STAGES, Run

FULL_COST_USD = {"main": 1540, "gold": 675}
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
    parser.add_argument("experiment", choices=["main", "gold"])
    parser.add_argument("--run", type=Path, default=data.ROOT / "runs/mine", help="output folder (default runs/mine)")
    parser.add_argument("--limit", type=int, help="only the first N filings")
    parser.add_argument("--stages", nargs="+", help="default: all stages of the experiment, in order")
    parser.add_argument("--reuse", action="store_true", help="take published reference points and facts")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--yes", action="store_true", help="really send the requests")
    args = parser.parse_args()

    stages = args.stages or STAGES[args.experiment]
    unknown = set(stages) - set(STAGES[args.experiment])
    if unknown:
        parser.error(f"unknown stages {sorted(unknown)}; choose from {STAGES[args.experiment]}")
    if args.reuse:
        stages = [s for s in stages if s not in [stage for _, stage in REUSABLE[args.experiment]]]
    run = Run(args.experiment, args.run / args.experiment, args.limit, args.workers)
    total, chosen = len(data.cases(args.experiment)), len(run.cases)

    print(f"experiment: {args.experiment}, filings: {chosen} of {total}, stages: {', '.join(stages)}")
    print(f"models: {openrouter.model_id('astra')}, {openrouter.model_id('opus')}")
    print(f"answers to produce and judge: {len(run.schedule())}")
    print(f"rough cost at list prices: ${FULL_COST_USD[args.experiment] * chosen / total:,.0f} "
          "(all stages; filings differ in size)")
    if not args.yes:
        print("Nothing was sent. Add --yes to run.")
        return
    if args.reuse:
        reuse_published(args.experiment, run)
    for stage in stages:
        run.stage(stage)
    print(f"done. Now: python analyze.py --run {args.run}")


if __name__ == "__main__":
    main()
