# Full Filing vs. Extracted Facts in LLM Justification of Investment Assessments

An analyst can ask a large language model to explain the attractiveness and risks of a company from its 10-K or 10-Q filing. A full filing costs tens of thousands of tokens per request. Does the explanation lose important information, or its grounding in the source, when the model receives only a short set of extracted facts with verbatim quotes?

This repository holds the code, the inputs, every model answer and judgment, and the human labels of that study.

![Study design](figures/design.png)

## Design

- **Filings:** 66 filings of US-listed companies (33 10-K, 33 10-Q, 6 per sector).
- **Inputs:** A full filing; B passages found by BM25/RRF search; C up to 20 extracted facts with quotes; D the facts with surrounding context; E facts with random text (control).
- **Assessors:** GPT-6 Astra and Claude Opus 5.5, two repeats each, 1,144 answers.
- **Yardstick:** 12 material points per filing, drafted by Opus and audited by Astra before any answer was produced.
- **Judge:** GPT-6 Astra with the full filing, blind to the input variant. Two human reviewers checked samples of its labels.
- **Follow-ups:** facts against a prose summary of the same size, and a second judge from another model family (see below).
- **Statistics:** the filing is the unit; 95% bootstrap intervals over 10,000 draws stratified by sector; sign-flip permutation test for the primary contrast (C − A coverage, Astra).

## Results

| Input | Median input tokens | Coverage of points, % (Astra / Opus) | Fully supported claims, % (Astra / Opus) |
|---|---:|---:|---:|
| A full filing | 62,830 | 30.2 / 36.7 | 98.8 / 95.3 |
| B passages | 11,796 | 22.4 / 30.7 | 99.0 / 94.3 |
| C facts with quotes | 2,157 | 32.4 / 41.0 | 99.0 / 94.5 |
| D facts with context | 11,869 | 31.9 / 39.8 | 99.2 / 96.0 |
| E facts with random text | 11,792 | 31.9 / 39.6 | 99.4 / 95.2 |

E was first run on 22 filings; the other 44 were added after the main results were known. The row covers all 66 (see the follow-up checks).

With facts instead of the full filing, no loss of coverage or claim support was found. Coverage was slightly higher: +2.3 pp [0.2; 4.4] for Astra (permutation p = 0.058) and +4.4 pp [2.1; 6.7] for Opus (p = 0.002).

![Coverage differences](figures/coverage_difference.png)

An answer covers far fewer points than its input contains, for every reduced input:

![Points present in the input and covered in the answer](figures/input_vs_answer.png)

Token use (Astra, mean input tokens per filing). Extraction is paid once, so facts pay off from the second use of a filing.

| Uses of one extraction | Full filing | Extraction + facts | Difference |
|---:|---:|---:|---:|
| 1 | 66,480 | 70,262 | +5.7% |
| 2 | 132,959 | 72,745 | −45.3% |
| 4 | 265,918 | 77,712 | −70.8% |
| 8 | 531,836 | 87,645 | −83.5% |

The rows for 2, 4 and 8 uses are computed from the means, not from separate runs.

### Replication on human-annotated events

The 12 points were written by models. The comparison of A and C was therefore repeated on 68 other filings, against 594 key events that one annotator had marked earlier for a different task (544 answers, intervals stratified by form).

| | Astra | Opus |
|---|---:|---:|
| Coverage with the full filing, % | 6.1 | 15.5 |
| Coverage with facts, % | 7.3 | 17.0 |
| C − A, pp [95% interval] | +1.2 [−0.2; 2.5] | +1.5 [−0.5; 3.6] |
| C − A without 22 damaged events (see below) | +1.5 [0.1; 3.0] | +1.7 [−0.3; 3.8] |

Coverage is low under both inputs, and the lists of model points and human events differ strongly (71% of events match no point).

### Human checks of the judge

| Check | Agreement | Cohen's κ |
|---|---|---|
| Point present in the answer: two reviewers with each other | 93.6% | 0.86 |
| Point present: each reviewer with the judge | 94.7–96.2% | 0.89–0.92 |
| Claim fully supported: two reviewers with each other | 82.0% | 0.18 |
| Claim fully supported: each reviewer with the judge | 56.0–66.0% | 0.12–0.32 |
| Human-event reference, author with the judge (200 decisions) | 96.5% | 0.91 |

The claim sample deliberately over-represents claims the judge flagged. Agreement on claim support is weak, so treat the claim-support figures with more caution than the coverage figures.

## Follow-up checks

All three were added after the main results were known. They use the same 66 filings and the reference points of the main experiment.

### Facts against a prose summary

Is a list of facts better than an ordinary retelling of the same length? GPT-6 Astra wrote a summary of each filing (F) aimed at the token count of its fact set, with one revision if the length was off by more than 10%. A summary has no block IDs, so the answer prompt asked for no quotes, and the answers from the facts were produced again under that prompt (C without quotes). Their values therefore differ from row C above. 528 answers, two repeats, same judge.

| Share, % | Astra: facts | Astra: summary | Difference, pp [95%] | Opus: facts | Opus: summary | Difference, pp [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Points covered | 33.0 | 28.3 | +4.7 [2.2; 7.1] | 42.0 | 38.4 | +3.6 [0.5; 6.8] |
| Details correct | 30.8 | 28.5 | +2.3 [−0.1; 4.7] | 41.8 | 37.2 | +4.6 [1.8; 7.5] |
| Claims fully supported | 99.0 | 98.7 | +0.3 [−0.5; 1.0] | 96.9 | 96.2 | +0.7 [−0.8; 2.1] |

Summaries had a median of 2,316 tokens (1,965–2,776) against a median target of 2,157. 65 of 66 were within 10% of the target, and 65 were longer than the matching fact set. The comparison covers the whole way of preparing the input; the effect of the quotes alone cannot be separated.

### A second judge

Gemini 3.8 Flash judged all saved A and C answers (528 answers, 66 filings) with the unchanged judge prompt.

| | Point present in the answer | Claim fully supported |
|---|---:|---:|
| Agreement with the Astra judge (κ) | 95.1% (0.89) | 96.9% (0.03) |

| C − A on 66 filings, pp [95%] | Astra judge | Gemini judge | Change |
|---|---:|---:|---:|
| Coverage, Astra answers | +2.3 [0.2; 4.4] | +2.1 [0.1; 4.1] | −0.2 [−1.4; 1.0] |
| Coverage, Opus answers | +4.4 [2.1; 6.7] | +4.0 [1.4; 6.6] | −0.3 [−2.2; 1.6] |

Gemini marked 4,222 of 4,224 claims as fully supported (the Astra judge, 4,092), so this check says nothing about the robustness of the claim-support figures. In 207 of the 528 answers at least one evidence quote was not found in the cited block (300 quotes; 50 of them are not found verbatim anywhere in the filing); `unverified_quotes` in `second_judge.jsonl.gz` counts them per answer.

### Control E on all filings

Does it matter that the added text in D surrounds the quotes? E replaces it with random blocks of the same budget. The control was first run on 22 filings; it was then extended to the other 44 with the same construction, prompts and judge (176 answers).

| Astra, pp [95%] | all 66 | first 22 | added 44 |
|---|---:|---:|---:|
| Points covered, E − D | 0.0 [−1.3; 1.2] | +1.3 [−0.2; 2.8] | −0.7 [−1.9; 0.6] |
| Details correct, E − D | −0.2 [−1.5; 1.0] | +1.0 [−0.5; 2.5] | −0.8 [−2.3; 0.6] |
| Claims fully supported, E − D | +0.2 [−0.4; 0.9] | 0.0 [−0.6; 0.6] | +0.3 [−0.6; 1.3] |

| Opus, pp [95%] | all 66 | first 22 | added 44 |
|---|---:|---:|---:|
| Points covered, E − D | −0.1 [−1.6; 1.3] | +1.1 [−1.5; 3.8] | −0.8 [−2.4; 0.9] |
| Details correct, E − D | 0.0 [−1.4; 1.5] | +1.0 [−0.8; 2.8] | −0.5 [−2.2; 1.3] |
| Claims fully supported, E − D | −0.9 [−2.2; 0.4] | 0.0 [−2.0; 2.0] | −1.3 [−2.7; 0.1] |

On all 66 filings no advantage of the neighbouring blocks over random ones was found. The input-availability check of E was completed afterwards on all 66 inputs with Opus 5.5 as judge, because the Astra usage limit was reached. Opus finds 80.4% of the material points in the E input (78.4% on the first 22 filings, 81.4% on the added 44). On the first 22 filings, the original Astra check gave 76.9%; the two judges agree on 95.5% of 264 labels (per-filing correlation 0.85). `input_availability_pct` in `main.json` keeps the Astra figure for 22 filings.

## Human reviewers

- Reviewer 1: Oleksii Ivanov, author of the study.
- Reviewer 2: Igor Kalinichenko ([ORCID 0009-0004-5124-5857](https://orcid.org/0009-0004-5124-5857)), Kherson State University, 27 Universitetska St., Kherson 73003, Ukraine, igorr.kalina@gmail.com.

The two reviewers labelled the same points and claims independently (columns `reviewer1` and `reviewer2` in `results/human_checks/`). The judge check on human-annotated events was done by reviewer 1 alone, who had also annotated the events.

## Reproduce the numbers (free, no API key)

Python 3.10 or newer.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python analyze.py
python make_figures.py
```

`analyze.py` recomputes every statistic from the saved answers, judgments and human labels and writes it to `results/tables/`. It takes a few minutes. `tiktoken` downloads its encoding file on first use.

## Run the models again (paid)

All requests go to [OpenRouter](https://openrouter.ai).

```bash
cp .env.example .env
```

Put your key into `.env`, then:

```bash
python run.py main --limit 1
```

This only prints the plan and a rough cost. Add `--yes` to send the requests:

```bash
python run.py main --limit 1 --yes
python analyze.py --run runs/mine
```

| Command | What it does | Rough cost at list prices, December 2026 |
|---|---|---:|
| `python run.py main --yes` | 66 filings, all stages | $1,540 |
| `python run.py gold --yes` | 68 filings, replication | $675 |
| `python run.py followup --yes` | summaries, their answers and judgments, second judge, control E | $760 |

Most of the cost is the judge, which reads the whole filing for every answer. Options: `--limit N` first N filings, `--reuse` take the published reference points and facts, `--stages` run selected stages, `--run DIR` output folder, `--workers N` parallel requests. A stopped run resumes with the same command.

## Known limitations

- The follow-up checks were added after the main results were known. Each summary was prepared once.
- The E answers for the 44 added filings were collected about a week after the D answers through the same model aliases, so a model change in between cannot be excluded.
- Second judge: a label was originally to be accepted only if every quote backing it was found verbatim in the cited block. After labels for 90 of the first 176 answers had been seen, this requirement was dropped: labels come from the first response, and a request is repeated only for structural errors. Over all 528 answers, at least one quote was not found in the cited block in 207 answers (300 quotes; 127 occur in another block, 123 span a block boundary, 50 are not verbatim in the filing). In 73 answers that had been asked twice, one of 876 coverage labels and none of 584 claim labels changed.
- Six filings per sector do not support sector-level conclusions. The study says nothing about stock returns or portfolio performance.
- The judge is one of the two assessor models.
- The human-event reference was marked by a single annotator, one statement per event.
- Damaged annotations: in 4 filings the event descriptions lost dollar signs, often with leading digits (`$330,000,000` became `30,000,000`), when the annotation files were written. The 22 affected events are listed in [`data/gold/damaged_events.json`](data/gold/damaged_events.json). They are kept as the judge saw them; `analyze.py` also reports the comparison without them.
- A human-event quote was found verbatim in the filing for 500 of 594 events. `analyze.py` reports the comparison restricted to those.

## Repository layout

```
run.py            paid rerun through OpenRouter
analyze.py        statistics from saved results
make_figures.py   figures of this page
filingfacts/      input variants, pipeline, output checks, statistics
prompts/          the prompts, as used
data/             filing lists, filing text in 180-word blocks, human events
results/main/     reference points, facts, answers, judgments
results/gold/     the same for the replication, plus point-to-event matches
results/followup/ summaries, answers, judgments, second-judge labels, added E runs
results/human_checks/   labels of the human reviewers
results/tables/   output of analyze.py
```

Result files are gzipped JSON Lines. A `job_id` such as `M001-opus-C_facts-2` means filing, assessor, input variant, repeat. Reduced inputs are not stored; they are rebuilt from the blocks and facts by `filingfacts/variants.py`.

## Source data

The filings are public documents from [SEC EDGAR](https://www.sec.gov/edgar). `data/*/cases.jsonl` gives the URL of each one and the SHA-256 of the text used here. That text is the visible text of the HTML filing, split into consecutive 180-word blocks; tables are flattened and images are not included.
