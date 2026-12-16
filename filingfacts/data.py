import gzip
import json
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROMPTS = ROOT / "prompts"
NUMERIC = {"market_data": "Not supplied; filing-only comparison. No valuation or current price inference."}
MODELS = ["astra", "opus"]
VARIANTS = {"main": ["A_full", "B_passages", "C_facts", "D_context", "E_random"], "gold": ["A_full", "C_facts"]}
_lock = threading.Lock()


def opener(path):
    return gzip.open if str(path).endswith(".gz") else open


def read_jsonl(path):
    with opener(path)(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def find(folder, name):
    for candidate in (folder / f"{name}.jsonl", folder / f"{name}.jsonl.gz"):
        if candidate.exists():
            return candidate
    return None


def table(folder, name, key):
    path = find(folder, name)
    return {row[key]: row for row in read_jsonl(path)} if path else {}


def append(folder, name, row):
    with _lock:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"{name}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def cases(experiment):
    return read_jsonl(DATA / experiment / "cases.jsonl")


def blocks(experiment, case_id):
    with gzip.open(DATA / "blocks" / experiment / f"{case_id}.json.gz", "rt", encoding="utf-8") as handle:
        return json.load(handle)


def metadata(case):
    keys = ["ticker", "company_name", "form", "filing_date", "accepted_date", "sector"]
    return {**{k: case[k] for k in keys}, "numeric_context": NUMERIC}


def header_case(case):
    return {**case, "numeric_context": NUMERIC}


def human_events():
    return {row["case_id"]: row["events"] for row in read_jsonl(DATA / "gold" / "human_events.jsonl.gz")}


def prompt(name):
    return (PROMPTS / f"{name}.txt").read_bytes().decode("utf-8")
