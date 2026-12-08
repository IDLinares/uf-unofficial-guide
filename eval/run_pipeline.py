"""Run the golden questions through the real pipeline and save raw outputs.

The per-turn path mirrors app.chat():
    condense_query -> retrieve -> generate_response
and history is carried across turns like the Gradio app does.

Usage (repo root, with .env containing GROQ_API_KEY and chroma_db populated):
    python -m eval.run_pipeline                    # query rewriter ON
    python -m eval.run_pipeline --no-rewrite       # A/B: old concatenation fallback
    python -m eval.run_pipeline --runs 3           # repeat to measure noise
    python -m eval.run_pipeline --only mt-01 sf-02 # subset while debugging
"""
import argparse
import datetime
import json
import logging
import sys
import time
from pathlib import Path

from config import CHROMA_PATH, LLM_MODEL, N_RESULTS, REWRITE_MODEL
from eval.metrics import load_questions

RESULTS_DIR = Path(__file__).parent / "results"


def _with_retry(fn, *args, attempts: int = 4, base_delay: float = 5.0, **kwargs):
    """Call fn, backing off on errors (Groq rate limits are the usual cause)."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - any API error is retryable here
            if attempt == attempts:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            print(f"    ! {type(exc).__name__}: {exc} - retrying in {delay:.0f}s")
            time.sleep(delay)


def run_question(q: dict, rewrite: bool, sleep_s: float) -> dict:
    # Imported here so `--help` and import errors surface before heavy model loads.
    from generator import DISTANCE_THRESHOLD, generate_response
    from memory import build_retrieval_query, condense_query
    from retriever import retrieve

    history: list[dict] = []
    turns_out = []
    for message in q["turns"]:
        concat = build_retrieval_query(message, history)
        if not history:
            retrieval_query, status = message, "skipped"
        elif rewrite:
            retrieval_query = condense_query(message, history)
            # condense_query swallows API errors and returns the concatenation,
            # so detect that to report the fallback rate honestly.
            status = "fallback" if retrieval_query == concat else "rewritten"
        else:
            retrieval_query, status = concat, "disabled"

        chunks = retrieve(retrieval_query, verbose=False)
        answer = _with_retry(generate_response, message, chunks, history)

        turns_out.append({
            "user": message,
            "retrieval_query": retrieval_query,
            "rewrite_status": status,
            "chunks": [
                {
                    "filename": c.get("filename"),
                    "doc_title": c["doc_title"],
                    "section": c["section"],
                    "distance": round(c["distance"], 4),
                    # same filter generate_response applies; these are the RAGAS contexts
                    "used": c["distance"] <= DISTANCE_THRESHOLD,
                    "text": c["text"],
                }
                for c in chunks
            ],
            "answer": answer,
        })
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]
        time.sleep(sleep_s)
    return {"id": q["id"], "category": q["category"], "turns": turns_out}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-rewrite", action="store_true", help="use build_retrieval_query instead of condense_query")
    parser.add_argument("--runs", type=int, default=1, help="repeat the whole suite N times (one file per run)")
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these question ids")
    parser.add_argument("--sleep", type=float, default=1.0, help="seconds between turns (rate-limit cushion)")
    args = parser.parse_args()

    if not (Path.cwd() / Path(CHROMA_PATH)).exists():
        print(f"chroma_db not found at {CHROMA_PATH}; run from the repo root after ingestion.", file=sys.stderr)
        return 1

    questions = load_questions()
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {q["id"] for q in questions}
        if unknown:
            print(f"unknown ids: {sorted(unknown)}", file=sys.stderr)
            return 1
        questions = [q for q in questions if q["id"] in wanted]

    # Import memory first: it sets its own logger to INFO on import, which would
    # undo a level set beforehand. Rewrites are recorded in the results file instead.
    import memory
    memory.logger.setLevel(logging.WARNING)
    label = "norewrite" if args.no_rewrite else "rewrite"
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    for run in range(1, args.runs + 1):
        print(f"\n=== run {run}/{args.runs} | {label} | {len(questions)} questions ===")
        results = []
        for q in questions:
            print(f"  {q['id']}: {q['turns'][-1][:70]}")
            results.append(run_question(q, rewrite=not args.no_rewrite, sleep_s=args.sleep))

        out_path = RESULTS_DIR / f"{label}_{stamp}_r{run}.json"
        payload = {
            "meta": {
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "label": label,
                "run": run,
                "top_k": N_RESULTS,
                "generator_model": LLM_MODEL,
                "rewrite_model": REWRITE_MODEL,
            },
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
