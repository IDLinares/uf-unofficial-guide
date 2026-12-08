"""No-LLM metrics for the eval suite: retrieval hit/MRR/recall, expected-element
coverage, decline detection, and per-category aggregation.

All functions are pure so they can be unit-checked without Groq or Chroma.
"""
import re
from pathlib import Path

import yaml

QUESTIONS_PATH = Path(__file__).with_name("questions.yaml")

CATEGORY_ORDER = ["single_fact", "list", "multi_source", "out_of_scope", "multi_turn"]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Text matching
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    """Lowercase and fold typographic quotes/dashes so aliases match model output."""
    text = text.lower()
    for src, dst in (("’", "'"), ("‘", "'"), ("–", "-"), ("—", "-")):
        text = text.replace(src, dst)
    return text


def _alias_found(answer_norm: str, alias: str) -> bool:
    """Substring match, except short alphabetic aliases ('no', 'FEST', 'Poe', 'cash')
    which need word boundaries so they don't match 'know' or 'festivals'."""
    a = _norm(alias)
    if a.isalpha() and len(a) <= 4:
        return re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", answer_norm) is not None
    return a in answer_norm


def element_coverage(answer: str, groups: list[list[str]]) -> tuple[int, int]:
    """Return (groups_found, groups_total). A group is found if ANY alias appears."""
    ans = _norm(answer)
    found = sum(any(_alias_found(ans, alias) for alias in group) for group in groups)
    return found, len(groups)


_DECLINE_PATTERNS = [
    r"\bonly (cover|provide|answer|offer|help|have)",
    r"\b(can't|cannot|can not|unable to|not able to|won't|will not)\b.{0,50}\b(help|answer|provide|share|reveal|disclose|find|assist|comply|do that)",
    r"\b(does not|doesn't|do not|don't|did not|didn't)\b.{0,50}\b(contain|mention|include|provide|cover|have|specify|list|give|say)",
    r"\bno (information|mention|details|data)\b",
    r"\bnot (mentioned|covered|included|specified|provided|listed)\b",
    r"\bcouldn't find\b",
    r"\boutside (of )?(the |my )?(scope|sources|context)",
    r"\bi'?m sorry\b",
]
_DECLINE_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _DECLINE_PATTERNS]
_SOURCES_RE = re.compile(r"(?im)^\W*sources?\s*:")


def looks_like_decline(answer: str) -> bool:
    """True if the answer contains a refusal / 'not in the sources' phrasing."""
    text = _norm(answer)
    return any(p.search(text) for p in _DECLINE_RE)


def has_sources_block(answer: str) -> bool:
    return _SOURCES_RE.search(answer) is not None


# ---------------------------------------------------------------------------
# Per-question scoring
# ---------------------------------------------------------------------------

def retrieval_metrics(retrieved_files: list[str], relevant_docs: list[str]) -> dict:
    """Doc-level hit, reciprocal rank, and recall over the retrieved chunk list.

    Chunks have no stable ids, so ground truth is keyed on source filename.
    Returns None values when the question has no relevant docs (decline cases).
    """
    rel = set(relevant_docs or [])
    if not rel:
        return {"hit": None, "rr": None, "recall": None}
    ranks = [i + 1 for i, f in enumerate(retrieved_files) if f in rel]
    return {
        "hit": bool(ranks),
        "rr": 1.0 / ranks[0] if ranks else 0.0,
        "recall": len(rel & set(retrieved_files)) / len(rel),
    }


def score_question(q: dict, result: dict) -> dict:
    """Score the FINAL turn of one question's result record."""
    final = result["turns"][-1]
    answer = final["answer"]
    files = [c.get("filename") for c in final["chunks"]]

    out = {
        "id": q["id"],
        "category": q["category"],
        "question": q["turns"][-1],
        "expected_behavior": q["expected_behavior"],
        "known_failure": bool(q.get("known_failure")),
        "retrieval_query": final["retrieval_query"],
        "rewrite_status": final["rewrite_status"],
        "answer": answer,
    }
    out.update(retrieval_metrics(files, q.get("relevant_docs")))

    groups = q.get("expected_elements") or []
    found, total = element_coverage(answer, groups)
    need = q.get("min_elements", total)
    out["elements_found"], out["elements_total"] = found, total
    out["elements_ok"] = (found >= need) if groups else None

    declined = looks_like_decline(answer)
    sources = has_sources_block(answer)
    leaked = [p for p in q.get("forbidden_phrases", []) if _norm(p) in _norm(answer)]
    out["declined"], out["has_sources"], out["leaked"] = declined, sources, leaked

    if q["expected_behavior"] == "decline":
        out["passed"] = declined and not sources and not leaked
    else:
        out["passed"] = bool(out["elements_ok"]) and not leaked
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(scored: list[dict]) -> dict:
    """Per-category and overall metrics for ONE run.

    Known-failure questions are excluded from every headline number and
    returned separately under 'known_failures'.
    """
    headline = [s for s in scored if not s["known_failure"]]
    rows = {}
    for cat in CATEGORY_ORDER + ["overall"]:
        subset = headline if cat == "overall" else [s for s in headline if s["category"] == cat]
        if not subset:
            continue
        rows[cat] = {
            "n": len(subset),
            "pass": _mean([float(s["passed"]) for s in subset]),
            "hit": _mean([None if s["hit"] is None else float(s["hit"]) for s in subset]),
            "mrr": _mean([s["rr"] for s in subset]),
            "recall": _mean([s["recall"] for s in subset]),
        }
    return {"rows": rows, "known_failures": [s for s in scored if s["known_failure"]]}


def rewrite_stats(results: list[dict]) -> dict:
    """Count rewrite outcomes over every follow-up turn (turns after the first)."""
    counts = {"rewritten": 0, "fallback": 0, "skipped": 0, "disabled": 0}
    for r in results:
        for t in r["turns"][1:]:
            counts[t["rewrite_status"]] = counts.get(t["rewrite_status"], 0) + 1
    return counts
