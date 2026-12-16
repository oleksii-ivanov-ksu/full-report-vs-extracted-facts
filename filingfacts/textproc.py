from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import re
import unicodedata

import tiktoken


ENC = tiktoken.get_encoding("cl100k_base")


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def norm(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value).casefold())


def tokens(value: str) -> int:
    return len(ENC.encode(value, disallowed_special=()))


def digest(value: bytes | str) -> str:
    if isinstance(value, str):
        value = value.encode()
    return hashlib.sha256(value).hexdigest()


def parse_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def render(blocks: list[dict]) -> str:
    return "\n\n".join(f"[{b['source_id']}] {b['text']}" for b in blocks)


def case_header(case: dict) -> str:
    return compact({k:case[k] for k in ["ticker","form","filing_date","sector","numeric_context"]})


def ranked_blocks(blocks: list[dict]) -> list[int]:
    split=lambda s: re.findall(r"[a-z0-9]+",s.lower())
    docs=[Counter(split(b["text"])) for b in blocks]
    df=Counter(w for d in docs for w in d)
    n=len(docs); avg=sum(sum(d.values()) for d in docs)/n
    queries=["revenue sales organic growth acquisition decline", "earnings net income margin profitability impairment", "liquidity cash flow debt borrowing maturity covenant", "risk litigation legal regulatory contingency", "guidance outlook forecast demand uncertainty", "acquisition divestiture restructuring business combination", "dividend repurchase capital shares", "operations supply customer competition material change"]
    scores=Counter()
    for q in queries:
        values=[]
        for i,d in enumerate(docs):
            length=sum(d.values()); score=0.
            for term in split(q):
                tf=d[term]
                if tf: score+=math.log(1+(n-df[term]+.5)/(df[term]+.5))*tf*2.5/(tf+1.5*(.25+.75*length/avg))
            values.append((score,i))
        for rank,(score,i) in enumerate(sorted(values,key=lambda x:(-x[0],x[1]))):
            if score>0: scores[i]+=1/(60+rank+1)
    return sorted(range(n),key=lambda i:(-scores[i],i))


def evidence_quote_visible(quote: str, evidence: str, variant: str) -> bool:
    if not quote.strip():
        return False
    if variant in {"C_facts", "D_context"}:
        parts = evidence.split("\n\nSOURCE CONTEXT\n", 1)
        facts = json.loads(parts[0])["facts"]
        texts = [f[k] for f in facts for k in ("description", "source_quote")]
        if len(parts) == 2:
            texts.append(re.sub(r"\[S\d{5}\]", "", parts[1]))
    else:
        texts = [re.sub(r"\[S\d{5}\]", "", evidence)]
    needle = norm(quote)
    return any(needle in norm(text) for text in texts)


def validate_view(answer) -> bool:
    return (isinstance(answer,dict) and type(answer.get("view_bps")) is int and -300<=answer["view_bps"]<=300
            and answer.get("confidence") in ["low","medium","high"] and isinstance(answer.get("summary"),str)
            and isinstance(answer.get("limitations"),list) and isinstance(answer.get("claims"),list)
            and all(isinstance(c,dict) and all(isinstance(c.get(k),str) for k in ["statement","source_id","source_quote"]) for c in answer["claims"]))
