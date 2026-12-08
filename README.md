# The Unofficial Guide to Gainesville

A Retrieval-Augmented Generation (RAG) system designed to help University of Florida students and Gainesville residents discover local activities, events, and experiences on and off-campus.

---

## Domain

**Topic**: Activities and experiences around the University of Florida and Gainesville.

While the university's official channels focus heavily on campus events, they often provide sparse information about off-campus opportunities. This system compiles local knowledge from various sources to provide a comprehensive guide to what the city has to offer, from budget-friendly outdoor activities to local food and live music.

---

## Document Sources

The system uses a variety of sources to provide a well-rounded view of the area, including blogs, Reddit discussions, and review sites.

| #   | Source                  | Description/Type                                                                               | URL or Location                                                                                                 |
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

**Chunk size:** 600 characters
**Overlap:** 100 characters

**Reasoning:**
Most of the documents consist of lists with short paragraph descriptions of specific activities. A chunk size of 600 characters ensures that each chunk stays focused on a single activity, while the 100-character overlap (roughly 15%) provides enough context for longer descriptions and FAQs.

A **recursive chunking strategy** was utilized (Paragraph breaks `\n\n` -> Line breaks `\n` -> Sentences -> Characters) because it naturally aligns with the list-heavy structure of the source documents.

Texts were pre-processed to remove extra URLs, decode HTML entities, and strip promotional content (such as hotel promotions) to eliminate bias. Headers were standardized to ensure context was maintained recursively.

**Final chunk count:** 175 Chunks

---

## Embedding Model & Retrieval

**Model used:** `sentence-transformers` (`all-MiniLM-L6-v2`)
**Top-k Retrieval:** ChromaDB similarity query, k=5

The system uses a lightweight local embedding model. For context structure, the section or source context is prepended to the chunk before embedding. Retrieving the top 5 chunks works well with the small-to-medium chunk sizes, allowing the system to gather context across multiple activities without exceeding typical LLM context windows.

---

## Grounded Generation

To prevent hallucinations, the system relies on strict grounding via prompt engineering.

**System Prompt Snippet:**

```
You are an activities guide for the University of Florida and the surrounding Gainesville, Florida area.
You answer questions strictly using context from the source documents provided — never from your own prior knowledge or any outside sources.

Rules you must always follow:
- Use only the context chunks supplied with each query to form your answer. If the context does not contain enough information to answer, say so explicitly — never fill gaps with outside knowledge or assumptions.
- Every factual claim in your response must be directly supported by the provided context.
- At the end of every response, show a source list with each unique source document title you drew from.
```

To further enforce grounding, retrieved chunks with a distance threshold > 1 are discarded as irrelevant. All remaining chunks are passed to the LLM along with their document title and nearest section heading.

---

## Conversational Memory

Follow-up questions are handled by **query condensing**. On every turn after the first, a small LLM (`openai/gpt-oss-20b`) rewrites the latest message plus the last 2 exchanges into one standalone search query, which is used for retrieval (e.g. "what about for kids?" after a museum question becomes "museums for kids in Gainesville"). The generator still answers the user's original message and sees only the last 3 exchanges. If the rewrite fails, the system falls back to concatenating recent user messages. Rewrites are logged to the server console. Settings are in `config.py`; see `ARCHITECTURE.md` for the reasoning and trade-offs. In an A/B against the old concatenation method on 5 multi-turn test conversations, condensing raised pass rate from 0.60 to 1.00 with no fallbacks (details under System Evaluation).

---

## System Evaluation

The RAG pipeline is evaluated against a hand-curated golden set of **25 questions** (`eval/questions.yaml`): 5 categories x 5 questions covering single-fact lookups, lists, multi-source synthesis, out-of-scope questions the system must decline, and multi-turn follow-ups. Scoring is automatic (no LLM judge): document-level retrieval metrics (hit@5, MRR, recall@5), expected-answer-element coverage, and decline detection. See `ARCHITECTURE.md` for the full metric definitions.

**Results (query rewriter on, one run, known-failure question excluded, n=24):**

| Category     | n   | Pass rate | Hit@5 | MRR  | Recall@5 |
| ------------ | --- | --------- | ----- | ---- | -------- |
| single_fact  | 5   | 0.60      | 1.00  | 1.00 | 1.00     |
| list         | 5   | 0.60      | 1.00  | 0.87 | 0.90     |
| multi_source | 5   | 0.40      | 1.00  | 0.73 | 0.67     |
| out_of_scope | 4   | 1.00      | n/a   | n/a  | n/a      |
| multi_turn   | 5   | 1.00      | 1.00  | 0.80 | 0.90     |
| **overall**  | 24  | 0.71      | 1.00  | 0.85 | 0.87     |

**Memory A/B (rewriter vs. the old concatenation method):** the rewriter raised multi-turn pass rate from 0.60 to 1.00 and hit@5 from 0.80 to 1.00. Single-turn categories use the same retrieval path in both runs, so their differences (up to 0.20) are generation noise, not signal.

**How to read these numbers:**

- **Retrieval is strong, generation is the weak point.** The right document was retrieved for every question in the headline set (hit@5 = 1.00; the known-failure beach question is the one miss), so most failures come from the answer: incomplete lists, or items the keyword labels did not anticipate (the "eat cheap" question is a valid, grounded answer scored 0/4).
- **Known failure (excluded from the table):** "Can I walk to the beach from campus?" The sources only give the distance from Gainesville in general (about 75 miles), so the ideal answer is a caveated one. The system refuses flatly instead.
- **Date awareness:** asked whether the Florida Museum is open "right now", the system reports it is closed and expected to reopen in 2026 but does not note that it may already be open, since the generator has no date.
- **Caveats:** one run per configuration, a non-deterministic generator, and only 5 questions per category. This shows direction, not statistical significance. Repeat runs and RAGAS generation metrics (faithfulness, answer relevancy) are planned.

**Reproduce:**

```bash
python -m eval.run_pipeline                 # rewriter on
python -m eval.run_pipeline --no-rewrite    # old memory method
python -m eval.report <rewrite.json> --vs <norewrite.json>
```

Raw outputs and the full A/B report are in `eval/results/`.
