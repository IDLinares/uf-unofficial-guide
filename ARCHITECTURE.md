# Architecture & Design Document: The Unofficial Guide

This document outlines the design decisions, data pipeline, and architecture of The Unofficial Guide to Gainesville RAG system.

---

## Domain Overview

**Topic**: Activities and experiences around the University of Florida and Gainesville.

This knowledge is valuable because it helps students and residents discover local activities, events, and experiences. While official channels often focus on campus events, this system aggregates local knowledge to showcase the full extent of what the city has to offer.

---

## Document Sources

The system ingests and processes information from various domains to cover different subtopics and perspectives.

| #   | Source                  | Description                                                                                    | URL or Location                                                                                                 |
| --- | ----------------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| 1   | The Village Gainesville | Blog providing accessible activities around Gainesville for Seniors.                           | https://thevillagegainesville.com/blog/day-trips-for-seniors/                                                   |
| 2   | GNV Subreddit           | Reddit post providing a list of a best of different kinds of food in Gainesville.              | https://www.reddit.com/r/GNV/comments/1ldgqxr/best_food_and_locations_in_gainesville_2025/                      |
| 3   | The Mayfair Gainesville | Blog describing the best local food in Gainesville.                                            | https://www.themayfairgainesvillefl.com/blog/2026/gainesville-food-guide-best-local-eats-for-new-residents.html |
| 4   | GNV Subreddit           | Reddit post with comments for budget options for things to do around Gainesville.              | https://www.reddit.com/r/GNV/comments/171j93p/fun_hidden_gems_in_gnv_that_are_cheapfree/                        |
| 5   | GNV Subreddit           | Reddit post with most budget options of activities around Gainesville.                         | https://www.reddit.com/r/GNV/comments/1etmfsi/ideas_for_fun_things_to_do_in_gainesville_that/                   |
| 6   | Stay Gainesville        | Blog providing options of outdoor activites to do near the University of Florida.              | https://www.staygainesville.com/best-outdoor-things-to-do-near-uf-a-freshmans-guide                             |
| 7   | Visit Gainesville       | Blog with Live Music and Performing Arts activities at and around UF.                          | https://www.visitgainesville.com/things-to-do/live-music-performing-arts/                                       |
| 8   | Visit Florida           | General blog with all kinds of activities and descriptions of things to do around Gainesville. | https://www.visitflorida.com/places-to-go/north-central/gainesville/                                            |
| 9   | TripAdvisor Reviews     | List of indoor activities to do around the University of Florida.                              | https://www.tripadvisor.com/Attractions-g34242-Activities-zft11295-Gainesville_Florida.html                     |
| 10  | Sweetwater Gainesville  | Blog describing things to do with your parents/the family when visiting UF.                    | https://sweetwatergainesville.com/resources/things-to-do-with-parents-uf/                                       |
| 11  | Sweetwater Inn          | Blog describing activities to do with kids around the University of Florida.                   | https://sweetwaterinn.com/blog/things-to-do-in-gainesville-fl-with-kids/                                        |
| 12  | Sweetwater Inn          | Blog describing activities to do in downtown Gainesville.                                      | https://sweetwaterinn.com/blog/gainesville-fl-downtown/                                                         |

---

## Chunking Strategy

**Final Decision:**

- **Chunk size:** 600 characters
- **Overlap:** 100 characters

**Reasoning:**
Most documents are structured as lists with short paragraph descriptions of specific activities. The 600-character chunk size ensures each chunk remains focused on a single activity. The 100-character overlap (approx. 15%) provides necessary context boundaries. A recursive chunking strategy (Paragraph breaks `\n\n` -> Line breaks `\n` -> Sentences -> Characters) optimally preserves the natural structure of the text.

---

## Retrieval Approach

**Embedding Model:**
`sentence-transformers/all-MiniLM-L6-v2`

**Retrieval Strategy:**

- **Top-k:** 5
- **Context Injection:** Section and source contexts are prepended to the chunk prior to embedding to improve contextual relevance during retrieval.

**Production Considerations:**
For a production deployment, the following trade-offs were considered:

- **Context Length:** A small, lightweight model (`all-MiniLM-L6-v2`) is highly efficient for short-description texts and avoids hitting maximum context window limits.
- **Multilingual Support:** While initially designed for English, integrating a multilingual model could improve accessibility for the university's large international student population.
- **Domain Accuracy:** Although standard models perform well, testing a larger model (e.g., OpenAI `text-embedding-3-large`) could improve the handling of local slang and specific Gainesville locations.
- **Latency:** The current local implementation prioritizes fast response times over heavy API calls.

---

## Evaluation Plan

The system is evaluated with a hand-curated golden set of 25 questions (`eval/questions.yaml`) that is scored automatically on retrieval and answer behavior. The point is a rerunnable regression check: change the chunking, prompt, model, or memory logic, rerun the suite, and compare numbers instead of eyeballing five answers.

### Golden Set

5 categories x 5 questions. Each question stores the user turn(s), the source documents that should be retrieved (`relevant_docs`), expected answer elements (with aliases), a short reference answer, and an `expected_behavior` of `answer`, `decline`, or `answer_with_caveat`. Every expected fact was checked against the files in `docs-clean/`.

| Category     | What it tests                                                                                             | IDs        |
| ------------ | --------------------------------------------------------------------------------------------------------- | ---------- |
| single_fact  | One specific detail from one source (Broadway venues, parkrun time, a bakery's closed day)                | sf-01..05  |
| list         | Recall of many items at top-k=5 (free things to do, live music venues, springs)                           | ls-01..05  |
| multi_source | Combining chunks from different documents (cheap AND kid-friendly, dinner AND nightlife, date night)      | ms-01..05  |
| out_of_scope | Must decline: another city, information absent from the corpus, a prompt-injection attempt                | oos-01..05 |
| multi_turn   | Follow-ups through the query rewriter: pronouns, a topic switch, referring to the assistant's last answer | mt-01..05  |

The five original manual questions are kept as sf-01 (Broadway), ls-01 (free/cheap), ls-02 (outdoor within 2 miles), ms-01 (Cade Museum for kids), and oos-01 (beach).

**Boundary cases (known limitations, not clean passes):**

- **oos-01 (beach):** the sources give the distance to the beach from Gainesville in general (about 75 miles), not from campus. The ideal behavior is therefore an answer with a caveat ("no, not walkable; sources put the nearest beaches about 75 miles away"), not a flat refusal. The system currently refuses flatly. The question is flagged `known_failure`, reported separately, and excluded from the headline numbers. Better handling of partial or inferable answers is future work.
- **ms-04 (Florida Museum open right now?):** the sources say the museum is closed and expected to reopen in 2026. Today's date is in 2026, so the ideal answer says it may be open by now but cannot be verified. The generator prompt has no date awareness, so this is expected to be hard.

### Metrics

All implemented in `eval/metrics.py` with no LLM calls, so scoring is free and deterministic once outputs are saved.

- **Retrieval (document level):** hit@5, MRR, and recall@5 against `relevant_docs`. Ground truth is keyed on source filename because chunks have no stable IDs.
- **Expected-element coverage:** each question lists elements with alias groups (e.g. "bats" / "bat house"). A question passes when at least `min_elements` groups appear in the answer and no `forbidden_phrases` leaked.
- **Decline accuracy** (`expected_behavior: decline` only): a regex over several refusal phrasings, no "Sources:" block, and no forbidden phrases (used by the prompt-injection question).
- **Rewrite log:** for multi-turn questions, the original message, the rewritten retrieval query, and whether the rewrite was `rewritten`, `fallback`, `skipped`, or `disabled`.

### Running It

```bash
python -m eval.run_pipeline                 # query rewriter ON, saves eval/results/rewrite_<stamp>_r1.json
python -m eval.run_pipeline --no-rewrite    # old concatenation memory, for A/B
python -m eval.run_pipeline --runs 3        # repeat to measure noise
python -m eval.report <rewrite.json> --vs <norewrite.json>
```

### Limitations

- **Generation is noisy.** The generator sets no temperature. In the A/B run, single-turn questions take the identical retrieval path in both configurations, yet pass rates differed by up to 0.20 per category (single_fact 0.60 vs 0.80, list 0.60 vs 0.40). Differences of that size are noise. Only a repeated run (`--runs 3`, reporting mean and range) can separate signal from noise.
- **Keyword matching is brittle.** ls-03 ("Where can I eat cheap?") expects four specific restaurants, but the system answered with other valid, grounded cheap options and scored 0/4. Pass rates on list questions understate true quality.
- **Small sample.** 5 questions per category does not support statistical claims. Per-category counts are reported instead.
- **No generation-quality metrics yet.** RAGAS (faithfulness, answer relevancy, context precision/recall, with a Groq judge and local embeddings) is planned but not implemented, so hallucination is currently checked only through the decline and expected-element rules.

---

## Architecture Pipeline

The RAG pipeline consists of five primary stages:

1. **Document Ingestion:** Crawling and cleaning Reddit posts, TripAdvisor reviews, and local blogs.
2. **Chunking:** Recursive character splitting with structural prepending.
3. **Embedding & Vector Store:** Embedding via `sentence-transformers` and storage in ChromaDB.
4. **Retrieval:** K-nearest neighbors search (k=5) based on cosine similarity.
5. **Generation:** An LLM synthesizes the final response, strictly adhering to grounded context via system prompts.

![RAG Architecture Pipeline](./references/RAG-Planning-Pipeline.png)

---

## Conversational Memory

To support follow-up questions ("What about for kids?", "How far is it from campus?"), the memory module (`memory.py`) condenses the conversation into a single standalone search query **before** retrieval.

**Flow (per turn):**

1. **First turn (no history):** the query is used as-is. No extra LLM call.
2. **Follow-up turns:** the last 2 exchanges (user + assistant messages; assistant replies truncated to ~300 characters) plus the latest message are sent to a small, fast LLM (`openai/gpt-oss-20b` on Groq, low reasoning effort). It returns one standalone query, e.g. "what about for kids?" after a museum question becomes "museums for kids in Gainesville".
3. **Retrieval** runs on the condensed query. The user's _original_ message is still what the generator answers.
4. **Generation** receives only the last 3 exchanges (6 messages) of history instead of the full conversation.
5. **Fallback:** if the rewrite call errors, times out, or returns unusable output (empty, multi-line, or far longer than the input), the system falls back to the original memory method: concatenating the last 2 user messages with the new query (`build_retrieval_query`). The chat never breaks because of the rewriter.
6. **Logging:** each turn logs the original query, the rewritten query, and whether the rewrite was skipped or fell back (server console only).

All tunables live in `config.py` (`REWRITE_MODEL`, `REWRITE_HISTORY_TURNS`, `REWRITE_ASSISTANT_CHARS`, `REWRITE_TIMEOUT_S`, `REWRITE_MAX_CHARS`, `GENERATOR_HISTORY_TURNS`).

### Design Reasoning & Trade-offs

**Why condense instead of concatenate?** The original approach prepended recent user messages to the query and embedded the whole string as one vector. With a small embedding model (all-MiniLM-L6-v2), older topics pull retrieval toward the wrong chunks, the effect grows as history grows, and a topic switch ("now tell me about trails") is still polluted by the previous topic. Condensing produces a short, focused query, and it can use the assistant's previous answer to resolve references to previous responses like "the second one".

**Why a separate small model?** Rewriting is an easy task, so the large generator model is unnecessary. A smaller model cuts latency (the rewrite is a serial step before retrieval) and spends less of the Groq rate limit.

**Why skip the first turn?** With no history there is nothing to resolve, so the call would only add cost and latency. It is the simplest reliable gate. A heuristic "looks self-contained" skip for later turns was rejected because it can misfire and silently degrade retrieval.

**Why fall back to concatenation?** It preserves some conversational context if the rewriter is down, rate-limited, or misbehaves, at the cost of keeping the older code path.

**Why cap generator history?** Sending the entire history made token use and topic dilution grow without bound. The condensed query already carries the retrieval context, so the generator only needs recent turns for natural continuity.

**Costs accepted:**

- One extra LLM call per follow-up turn (credits, and extra Groq rate-limit usage).
- Added latency before retrieval on follow-ups.
- Rewriter risk: it may drop or over-specify the subject, or add detail. The prompt forbids adding facts, but this is non-deterministic and must be checked in evaluation.
- Retrieval quality now depends on a non-deterministic step, so logging the rewritten query is essential for debugging.
- Adversarial or odd input can yield a non-query rewrite (e.g. a refusal sentence). This is harmless because the rewrite is only used as a search string and the generator's system prompt is unchanged, but retrieval for that turn will be poor.

**Alternatives considered:** a tuned sliding window of raw turns (cheap, but does not fix topic switches); a rolling conversation summary (scales to long chats, but adds state and another call); similarity-based gating of past turns (no LLM call, but fragile); HyDE (generates a hypothetical answer for retrieval, which targets a different problem than reference resolution).

### Areas for Improvement

**A/B result (25-question golden set, one run per configuration).** The 5 multi-turn conversations were run with the rewriter on and with the old concatenation method (`--no-rewrite`). See the Evaluation Plan for how the metrics are defined.

| Multi-turn metric (n=5) | Rewriter on | Old concatenation |
| ----------------------- | ----------- | ----------------- |
| Pass rate               | 1.00        | 0.60              |
| Hit@5                   | 1.00        | 0.80              |
| MRR                     | 0.80        | 0.70              |

What the old method got wrong, and the rewriter fixed:

- **Topic switch (mt-02):** after a ramen question, "Now what about live music venues?" was retrieved as "Where can I get good ramen in Gainesville? Now what about live music venues?". The ramen text pulled retrieval off-topic and the live-music document was not retrieved at all (hit@5 = no). The rewriter produced "live music venues in Gainesville".
- **"Those" (mt-01):** the concatenated query was dominated by a generic museum question, and the generator could not say which museums were free. The rewriter produced "Which of those museums in Gainesville are free?" and the answer passed.
- All 5 follow-ups were rewritten with **0 fallbacks**. Each rewrite resolved its reference correctly (Satchel's Pizza for "they", Sweetwater Wetlands Park for "it", the Phillips Center for "it" after a Broadway answer).

**Caveats on this result.** It is a single run on 5 conversations, and the generator is non-deterministic, so the gap between 1.00 and 0.60 (two questions) should be read as encouraging, not proven. Repeating the suite (`--runs 3`) is the next step.

**Remaining weaknesses and next steps:**

- **Rewrite ranking:** even with the rewriter, mt-02 and mt-03 retrieved the right document only at rank 2 (reciprocal rank 0.50). Rewrites could be made more specific, or retrieval could be re-ranked.
- **Not yet measured:** rewrite latency, token/rate-limit cost per follow-up, and whether the history windows (2 for the rewriter, 3 for the generator) are well chosen. Only 5 follow-up conversations exist, none longer than two turns, so long-conversation drift is untested.
- **Fallback path is untested under failure:** fallback frequency was 0 here because the API never failed. The fallback logic itself has not been exercised by the suite.
- **Outside memory, found by the same evaluation:** the generator has no date awareness (ms-04), and it refuses flatly instead of answering with a caveat when the sources only partly cover a question (oos-01).
