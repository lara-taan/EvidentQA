# Development results

How the settings were chosen. Everything on this page was measured on the **dev** split, so these scores are slightly optimistic. The final test results are in the [README](../README.md) and, in detail, in [results.md](results.md).

## Retrieval results (dev)

| | System |
|---|---|
| R0 | TF-IDF, cosine similarity |
| R1 | BM25 |
| R2 | Dense: `all-MiniLM-L6-v2` embeddings, exact cosine search |
| R3 | Hybrid: reciprocal rank fusion of R1 and R2 |
| R4 | R3's top 20, reranked by the cross-encoder `ms-marco-MiniLM-L6-v2` |

All five systems on the same 600 randomly chosen answerable dev questions. R4 was too slow to run on all of dev.

| System | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 [95% interval] | Median ms/question |
|---|---|---|---|---|---|---|
| R0 | 0.662 | 0.813 | 0.863 | 0.922 | 0.748 [0.695, 0.813] | 2 |
| R1 | 0.813 | 0.903 | 0.932 | 0.947 | 0.861 [0.812, 0.906] | 1 |
| R2 | 0.653 | 0.812 | 0.870 | 0.928 | 0.744 [0.701, 0.791] | 18 |
| R3 | 0.780 | 0.923 | 0.942 | 0.977 | 0.855 [0.820, 0.887] | 17 |
| R4 | 0.887 | 0.958 | 0.982 | 0.988 | 0.926 [0.890, 0.955] | 2,101 |

![Retrieval on dev](../results/figures/retrieval_dev.png)

- **The reranked hybrid is best.** R4 beats BM25 by 0.065 (95% interval 0.041 to 0.092) MRR@10.
- **Dense search alone loses to BM25**, by 0.117 (95% interval 0.069 to 0.172).
- **Fusion alone is no better than BM25 on MRR@10.** On all 1,985 dev questions the difference is 0.002 (95% interval -0.014 to 0.018). Its Recall@5 is higher, by 0.027 (95% interval 0.015 to 0.041), which gives the reranker better candidates.
- **The gain comes from questions that reword the passage.** When at most half of a question's words are in the gold passage, MRR@10 is 0.61 for BM25, 0.65 for dense and 0.82 for R4. When over 75% are, BM25 already reaches 0.99.

![Retrieval by word overlap](../results/figures/retrieval_dev_by_overlap.png)

- **Recall@k** is the share of questions whose gold passage is in the top k. Each question has one gold passage, so this is a hit rate.
- **MRR@10** averages 1/rank of the gold passage, counting 0 beyond rank 10.
- **Intervals** resample whole articles, because questions from one article are related. With 12 dev articles they are approximate.
- **Settings** were chosen by dev MRR@10, so dev scores of tuned systems are slightly optimistic. BM25: lowercasing, stopword removal, stemming, k1 = 0.9, b = 0.9. Fusion: constant 2, depth 100. Every setting tried is in `results/baselines_dev_tuning.csv` and `results/neural_dev_tuning.csv`.
- **No vector database:** with 1,204 passages, comparing against every vector is fast enough.

Source: `results/retrieval_dev*.csv`.

## Answer generation (dev)

| | Passages from | Answer |
|---|---|---|
| S0 | BM25 | Copies the sentence most similar to the question (no language model) |
| S1 | None | Generator from memory (closed-book) |
| S2 | BM25 | Generator |
| S3 | R4, the best retriever on dev | Generator |
| S4 | The gold passage | Generator: an upper bound, for answerable questions only |

**Generator:** `Qwen/Qwen2.5-0.5B-Instruct`, always taking the most likely next word, at most 64 tokens. The 1.5B version took 140 seconds for one answer on this laptop, against a median of 7 for the 0.5B version (10 answers), so it was not practical.

Same 90 dev questions for every system: 60 answerable and 30 unanswerable (S4: the 60 answerable ones).

| System | Contains a right answer | Token F1 | Unanswerable refused | Answerable wrongly refused | Cites a passage it was shown |
|---|---|---|---|---|---|
| S0 | 0.700 | 0.163 | 0.000 | 0.000 | 1.000 |
| S1 | 0.017 | 0.061 | 0.100 | 0.083 | n/a |
| S2 | 0.567 | 0.243 | 0.367 | 0.167 | 0.594 |
| S3 | 0.600 | 0.277 | 0.267 | 0.133 | 0.581 |
| S4 | 0.617 | 0.279 | n/a | 0.117 | 0.717 |

- **The generator is the weak link, not retrieval.** Even with the gold passage (S4), only 62% of answers contain a right answer, against 60% with retrieved passages (S3).
- **S2 and S3 are too close to separate** on 60 questions. The [test results](results.md) measure the difference with an interval.
- **The generator knows almost none of the answers by itself** (S1: 1 of 60), so it is not just reciting SQuAD from memory.
- **S0 contains the answer most often, but only because it copies long sentences.** Its token F1, which penalises extra words, is lower. It also never refuses.
- **It answers most questions it should refuse:** S3 refuses 27% of unanswerable ones.
- **Why "contains a right answer" and not exact match?** The generator writes full sentences and the gold answers are a few words, so an exact match would almost never happen.

**How the prompt and passage count were chosen.** Score: the average of "contains a right answer" and "unanswerable refused".

| Prompt | Passages | Contains a right answer | Unanswerable refused | Score |
|---|---|---|---|---|
| Rules + 2 examples | 1 (chosen) | 0.600 | 0.267 | 0.433 |
| Rules + 2 examples | 3 | 0.283 | 0.600 | 0.442 |
| Rules + 2 examples | 5 | 0.317 | 0.367 | 0.342 |
| Rules only | 1 | 0.633 | 0.167 | 0.400 |
| Rules only | 3 | 0.483 | 0.000 | 0.242 |

- One and three passages tie: the gap is smaller than one question. Near-ties go to fewer passages. **This tie rule was added after seeing these dev scores.** One passage also makes S3 and S4 directly comparable.
- The wording was revised several times after reading dev answers. In one version, "like [1]" in the rules made about a third of the answers a bare "[1]". Dev scores are therefore optimistic.

Source: `results/answers_dev_summary.csv`, `results/generation_dev_tuning.csv`, `results/generator_timing_*.json`.

## Faithfulness (dev)

**Definition:** the share of an answer's sentences that the passages shown to the generator support. `cross-encoder/nli-deberta-v3-small` reads passage sentences, alone and in neighbouring pairs, and gives the probability that they prove the answer sentence. The best-supporting piece counts, and 0.5 or more means supported.

| System | Answers scored | Refusals (not scored) | Mean faithfulness |
|---|---|---|---|
| S0 | 90 | 0 | 1.000 |
| S2 | 69 | 21 | 0.783 |
| S3 | 74 | 16 | 0.797 |
| S4 | 53 | 7 | 0.859 |

Refusals are never counted as faithful; otherwise a system that always refuses would look perfect. S1 has no passages, so the measure does not apply to it.

**Faithful is not the same as correct.** For S3 on answerable questions:

| | Supported | Not fully supported |
|---|---|---|
| **Contains a right answer** | 33 | 3 |
| **Does not** | 12 | 4 |

**Is the scorer itself right?** Tested on cases with a known answer:

| Case | Should be supported? | Judged supported |
|---|---|---|
| Sentences copied from the passage (50) | Yes | 100% |
| Answers checked against another article (50) | No | 6% |
| Answers checked against another passage of the same article (50) | Mostly no | 2% |
| Copied sentences with one number changed (26) | No | 12% |

**Known weaknesses:** it can miss a changed number, and it checks support, not whether the question was answered. "The Normans replaced the Normans as the ruling class" scores 0.99.

**How the threshold was chosen.** 0.5 is the natural midpoint of a probability. A much lower threshold was also tried on the known-answer cases:

| Threshold | Wrongly accepts: another article | another passage | changed number |
|---|---|---|---|
| **0.5 (used)** | 6% | 2% | 12% |
| 0.053 | 12% | 10% | 19% |

The lower threshold wrongly accepts more answers in all three checks, so 0.5 was kept. These are artificial cases, so they do not show how accurate the scorer is on real answers.

Source: `results/faithfulness_dev_*.csv`, `results/scorer_check_dev.csv`.
