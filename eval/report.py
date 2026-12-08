"""Score saved pipeline outputs (no LLM calls) and print a markdown report.

    python -m eval.report eval/results/rewrite_<stamp>_r1.json [more runs ...]
    python -m eval.report A_r1.json A_r2.json --vs B_r1.json B_r2.json    # A/B comparison

Multiple files in a group are treated as repeated runs of the same configuration
and reported as mean (min-max).
"""
import argparse
import json
import sys
from pathlib import Path

from eval.metrics import CATEGORY_ORDER, load_questions, rewrite_stats, score_question, summarize


def load_run(path: str, questions: dict) -> tuple[dict, list[dict]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    scored = [score_question(questions[r["id"]], r) for r in payload["results"]]
    return payload, scored


def _cell(summaries: list[dict], cat: str, key: str) -> str:
    vals = [s["rows"][cat][key] for s in summaries if cat in s["rows"] and s["rows"][cat][key] is not None]
    if not vals:
        return "n/a"
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return f"{mean:.2f}"
    return f"{mean:.2f} ({min(vals):.2f}-{max(vals):.2f})"


def _n(summaries: list[dict], cat: str) -> int:
    return next((s["rows"][cat]["n"] for s in summaries if cat in s["rows"]), 0)


def summary_table(title: str, summaries: list[dict]) -> list[str]:
    lines = [f"## {title}", "", f"Runs: {len(summaries)}. Known-failure questions excluded.", "",
             "| Category | n | Pass rate | Hit@5 | MRR | Recall@5 |", "|---|---|---|---|---|---|"]
    for cat in CATEGORY_ORDER + ["overall"]:
        if _n(summaries, cat):
            lines.append(
                f"| {cat} | {_n(summaries, cat)} | {_cell(summaries, cat, 'pass')} | {_cell(summaries, cat, 'hit')} "
                f"| {_cell(summaries, cat, 'mrr')} | {_cell(summaries, cat, 'recall')} |"
            )
    return lines + [""]


def compare_table(a: list[dict], b: list[dict], a_name: str, b_name: str) -> list[str]:
    lines = [f"## A/B: {a_name} vs {b_name}", "",
             f"| Category | n | Pass {a_name} | Pass {b_name} | Hit@5 {a_name} | Hit@5 {b_name} | MRR {a_name} | MRR {b_name} |",
             "|---|---|---|---|---|---|---|---|"]
    for cat in CATEGORY_ORDER + ["overall"]:
        if _n(a, cat) or _n(b, cat):
            lines.append(
                f"| {cat} | {_n(a, cat) or _n(b, cat)} | {_cell(a, cat, 'pass')} | {_cell(b, cat, 'pass')} "
                f"| {_cell(a, cat, 'hit')} | {_cell(b, cat, 'hit')} | {_cell(a, cat, 'mrr')} | {_cell(b, cat, 'mrr')} |"
            )
    return lines + [""]


def per_question_table(runs_scored: list[list[dict]]) -> list[str]:
    last = {s["id"]: s for s in runs_scored[-1]}
    lines = ["## Per question", "",
             "| id | category | passed | hit@5 | RR | elements | known failure |", "|---|---|---|---|---|---|---|"]
    for qid, s in last.items():
        passes = sum(next(x for x in run if x["id"] == qid)["passed"] for run in runs_scored)
        hit = "n/a" if s["hit"] is None else ("yes" if s["hit"] else "no")
        rr = "n/a" if s["rr"] is None else f"{s['rr']:.2f}"
        elems = f"{s['elements_found']}/{s['elements_total']}" if s["elements_total"] else "n/a"
        lines.append(f"| {qid} | {s['category']} | {passes}/{len(runs_scored)} | {hit} | {rr} | {elems} "
                     f"| {'yes' if s['known_failure'] else ''} |")
    return lines + [""]


def failures_section(runs_scored: list[list[dict]]) -> list[str]:
    failed = [s for s in runs_scored[-1] if not s["passed"]]
    lines = ["## Failures in the last run", ""]
    if not failed:
        return lines + ["None.", ""]
    for s in failed:
        tag = " (known failure)" if s["known_failure"] else ""
        snippet = s["answer"].replace("\n", " ")[:300]
        lines += [f"- **{s['id']}**{tag}: {s['question']}",
                  f"  - retrieval query: `{s['retrieval_query']}` ({s['rewrite_status']})",
                  f"  - elements {s['elements_found']}/{s['elements_total']}, declined={s['declined']}, "
                  f"has_sources={s['has_sources']}, leaked={s['leaked']}",
                  f"  - answer: {snippet}"]
    return lines + [""]


def rewrite_section(payloads: list[dict]) -> list[str]:
    counts: dict[str, int] = {}
    for p in payloads:
        for k, v in rewrite_stats(p["results"]).items():
            counts[k] = counts.get(k, 0) + v
    lines = ["## Rewrite log (follow-up turns)", "",
             f"Outcomes across all runs: {json.dumps(counts)}", "",
             "| id | user message | retrieval query | status |", "|---|---|---|---|"]
    for r in payloads[-1]["results"]:
        for t in r["turns"][1:]:
            lines.append(f"| {r['id']} | {t['user']} | {t['retrieval_query']} | {t['rewrite_status']} |")
    return lines + [""]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="result json files (repeated runs of one configuration)")
    parser.add_argument("--vs", nargs="+", metavar="FILE", help="second configuration to compare against")
    parser.add_argument("--out", help="also write the report to this markdown file")
    args = parser.parse_args()

    questions = {q["id"]: q for q in load_questions()}
    a_loaded = [load_run(p, questions) for p in args.runs]
    a_payloads, a_scored = [x[0] for x in a_loaded], [x[1] for x in a_loaded]
    a_summaries = [summarize(s) for s in a_scored]
    a_name = a_payloads[0]["meta"]["label"]

    lines = [f"# Eval report ({a_name})", ""]
    lines += summary_table(a_name, a_summaries)

    if args.vs:
        b_loaded = [load_run(p, questions) for p in args.vs]
        b_summaries = [summarize(x[1]) for x in b_loaded]
        b_name = b_loaded[0][0]["meta"]["label"]
        lines += compare_table(a_summaries, b_summaries, a_name, b_name)

    lines += per_question_table(a_scored)
    known = [s for s in a_scored[-1] if s["known_failure"]]
    if known:
        lines += ["## Known failures (excluded from headline)", ""]
        lines += [f"- **{s['id']}** passed={s['passed']}, elements {s['elements_found']}/{s['elements_total']}: "
                  f"{s['answer'].replace(chr(10), ' ')[:200]}" for s in known] + [""]
    lines += failures_section(a_scored)
    lines += rewrite_section(a_payloads)

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
