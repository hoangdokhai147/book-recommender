# Evaluation set

Hand-labelled queries used to measure recommendation quality
(`uv run python scripts/evaluate.py`).

## Files

| File              | Written by                                 | Content                                                                         |
| ----------------- | ------------------------------------------ | ------------------------------------------------------------------------------- |
| `queries.csv`   | human                                      | `id, query, category, tone, note`. Empty `category` / `tone` = no filter. |
| `judgments.csv` | script adds rows, human fills `relevant` | `query_id, isbn13, relevant, title, snippet`. `relevant` is `1` or `0`. |
| `baseline.json` | script (`--save`)                        | Metrics of the version used as reference.                                       |
| `after_*.json`  | script (`--save`)                        | Later runs. `baseline`, `after_p1`, `after_p3p2`: Chroma prototype (reproduce from the git tag `prototype-final`). `after_phase3`: RecommendationService, λ = 0.5. |

## Workflow

1. Run the script. Returned books without a label are appended to
   `judgments.csv` with an empty `relevant` cell, and the script stops.
2. Fill the empty cells using the rubric below, then run again.
3. Labels are reused by every later run: after a change, only the newly
   returned books need labelling.

## Rules

- Queries were written **before** looking at results.
- The query set is **frozen** once the baseline exists. Changing it means a
  new version of the set and a new baseline; numbers from different sets are
  not comparable.
- With ~20 queries, differences below ~0.05 are noise.

## Metrics

| Metric            | Meaning                                                                                                                          |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `p@5`, `p@16` | Share of relevant books in the first 5 / 16 slots. Empty slots count as misses.                                                  |
| `rr`            | 1 / rank of the first relevant book (averaged over queries: MRR).                                                                |
| `fill`          | Share of the 16 slots that were filled. Needs no labels.                                                                         |
| `tone_delta`    | Mean emotion score of the top 5 with the tone minus the top 5 of the same query without it. 0.0 = tone changed nothing. Empty when 5 or fewer results (nothing can move). Needs no labels. Replaced `tone_lift` (a ratio, unstable when scores are near 0) in task 0.5. |

Recall is not measured: only returned books are labelled.

## Rubric (draft, edit before labelling)

A book is **relevant (1)** if a reader who typed the query would plausibly pick it from the result list. Otherwise **0**.

1. **Central, not adjacent.** The queried subject must be central to the book. Exact keyword overlap is not required if the theme clearly matches (a novel centred on losing a loved one for `"coping with grief"` is **1** ). A neighbouring theme (guilt vs. forgiveness) or a shared word (`"Eyes of a   Blue Dog"` for a dog query) is **0** .
2. **Explicit constraints must hold.** Era, place, audience, form ("a story" = narrative: novel, stories, narrative memoir; not self-help or
   textbooks). A book that meets only some constraints is 0.
3. **Mood words in the query text** ("heartwarming") must not be clearly
   contradicted. The tone dropdown is ignored here; `tone_delta` measures it.
4. **Category filter:** If `category` is empty or `"All"`, ignore this rule. Otherwise, judge the book as it really is: a novel shown under
   `"Nonfiction"`, or an adult book under `"Children's Fiction"`, is  **0** .
5. **Evidence & missing/non-English data:** Judge from `title` + `snippet` (first 40 words) first; check the full `description` in the catalog only if `snippet` is cut off and ambiguous. Use own knowledge only when confident. Non-English books (for an English query, unless requested) and missing/`nan` descriptions that cannot be verified are  **0** . When unsure, label **0** and record why in a `note` (e.g., an extra `note` column or
   separate log).
6. **Each row on its own:** Two true editions of the same book get the same label. Derivative items (study guides, summaries, workbooks, companions) are **0** unless the query asks for study material.
