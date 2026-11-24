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

To ensure the system's accuracy, a curated set of test questions was designed. The system must retrieve the right information and synthesize an accurate answer without hallucinating.

| #   | Question                                                   | Expected Answer Elements                                                                                        | Source(s) Supporting Answer     |
| --- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| 1   | What are some free or cheap things to do in Gainesville?   | The Harn Museum, Springs (Poe Springs), Hawthorne Trails, Theater of Memory (Many other options from sources)   | GNV Subreddit                   |
| 2   | Are there any outdoor activities within 2 miles of campus? | Lake Alice, UF Bat Houses, Wilmot Botanical Gardens, Harn Museum, Depot Park, Gainesville-Hawthorne State Trail | Stay Gainesville                |
| 3   | Is the Cade Museum a good place for kids?                  | Yes, you can take your kids to the Cade Museum for kids to learn through interactive exhibits.                  | Sweet Water Inn & Visit Florida |
| 4   | Is there a place to see Broadway performances around UF?   | Yes at the Curtis C. Phillips Center for the Performing Arts and Constans Theater                               | Visit Gainesville               |
| 5   | Can I walk to the beach from campus?                       | No, the nearest beach is 75 miles. It would be a day trip destination. (System should decline answering)        | Visit Florida                   |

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

To support follow-up questions, a memory module is implemented to maintain conversational context. The system concatenates recent turns and injects them into the retrieval and generation phases, allowing the LLM to understand contextual references (e.g., "Where is it located?" after asking about a specific museum). Future iterations may explore full query-rewriting (HyDE) for more robust memory handling.
