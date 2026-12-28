# EvidentQA

Question answering over a document collection, with every answer checked against the retrieved evidence.

![The demo answering a question](docs/demo.jpg)

**Main findings (test set)**

- **Combining methods improves retrieval.** The reranked hybrid (R4) puts the right passage first for 90.2% of questions, against 81.5% for BM25. Dense search alone is worse than BM25.
- **Better retrieval did not measurably improve the answers.** The small generator is the limit: given the right passage, it still gives a right answer only 63% of the time.
- **Refusing is the weakest point.** The full system (S3) answers more than half of the questions it should refuse.

**Pending:** no human has checked the faithfulness scores yet. The error analysis shows the scorer can accept wrong claims, so they may be **too high**.

## How it works

```
question -> retriever (R0-R4) -> top passage -> generator -> answer [1] -> faithfulness check
```

| | Retriever | | Answering system |
|---|---|---|---|
| R0 | TF-IDF, cosine similarity | S0 | BM25, then copies the most similar sentence (no language model) |
| R1 | BM25 | S1 | Generator alone, no passages (closed-book) |
| R2 | Dense: `all-MiniLM-L6-v2` embeddings, exact cosine search | S2 | BM25 + generator |
| R3 | Hybrid: reciprocal rank fusion of R1 and R2 | S3 | R4 + generator (the full system) |
| R4 | R3's top 20, reranked by the cross-encoder `ms-marco-MiniLM-L6-v2` | S4 | Gold passage + generator (upper bound, answerable questions only) |

- **Generator:** `Qwen/Qwen2.5-0.5B-Instruct`, always taking the most likely next word, at most 64 tokens. The 1.5B version was not practical on this laptop: 140 seconds for one answer.
- **Faithfulness:** the share of an answer's sentences that the passages support, judged by the NLI model `nli-deberta-v3-small`.
- **No model is trained.** With 1,204 passages, exact search is fast enough, so there is no vector database.

## Setup

Python 3.11, CPU only, about 2 GB of downloads. In PowerShell:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe scripts\01_prepare_data.py
```

## Try it

**Demo** (about 10 seconds per question):

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Choose **My documents** to ask about your own PDF, TXT or MD files (in English, up to 20 MB each and 600 passages in total). Files stay in memory and are not saved. PDF text is cut into passages of at most 200 tokens, and each passage shows its file and page. Scanned PDFs cannot be read. This is a demo feature: **the scores below were measured on Wikipedia paragraphs, not on uploaded documents.**

**Notebook:** open `notebooks/walkthrough.ipynb`. It only loads saved results.

**Tests:**

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Reproduce the results

Run the scripts in `scripts/` in number order, for example `.\.venv\Scripts\python.exe scripts\02_explore_data.py`. Script 07 also needs a model and a count: `07_time_generator.py small 10`.

| Scripts | Stage | Time on a 2-core laptop |
|---|---|---|
| 01-02 | Prepare and explore the data | Minutes |
| 03-06 | Tune and compare retrievers on dev | 05 is slow: about 2 seconds per question |
| 07-12 | Time the generator, tune prompts, check the faithfulness scorer (dev) | 08 and 09: about an hour each |
| 13 | Freeze the settings | Seconds |
| 14-17 | Run the test set once, compute intervals, export answers to label | 14: about 70 minutes; 15: about 3 hours |
| 18-19 | Agreement with human labels (18); details behind the test results (19) | Seconds |

Long scripts save their progress and can be restarted. All settings and the random seed (42) are in `config.yaml`; settings chosen on dev are in `results/*_selected.json`.

**Quick mode:** add `--quick` to scripts 14 to 17 to try the whole pipeline on a few dev questions. It writes to `data/quick/` and never touches the test set.

**Test lock:** script 13 stores fingerprints of the settings and of the code that affects results. Scripts 14 to 17 refuse to run on test if any of them has changed since.

## Dataset

| | |
|---|---|
| Source | [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2), official validation split, fixed revision |
| Language and task | English; question answering with unanswerable questions |
| Records | 11,873 questions on 1,204 unique paragraphs from 35 Wikipedia articles |
| Labels | Accepted answer strings (none = unanswerable), and the source paragraph |
| Licence | CC BY-SA 4.0 |

**No train split is used, because no model is trained.** Dev is for choosing settings; test is for one final measurement.

| Split | Articles | Passages | Questions | Answerable | Unanswerable |
|---|---|---|---|---|---|
| Dev | 12 | 433 | 4,219 | 1,985 | 2,234 |
| Test | 23 | 771 | 7,632 | 3,929 | 3,703 |

- **Split by article**, so no article, passage or question wording is shared between dev and test. All 1,204 passages are searched for both splits.
- **Cleaning removed 22 questions:** 7 repeats, 14 with contradictory labels (the same question on the same paragraph marked both answerable and unanswerable), and 1 dev question also asked in test.
- **Passage length:** 107 passages (8.9%) exceed the 256-token limit of the embedding model, so they are split into overlapping chunks on sentence borders. A passage scores as its best chunk.

Source: `results/data_summary.json`, `results/exploration.json`.

**Preprocessing choices**

- **Tokenization:** for BM25, lowercasing, stopword removal and stemming scored best on dev. For TF-IDF, lowercasing alone did.
- **Sequence length:** the median passage has 147 tokens. Only passages over the embedding model's 256-token limit are split, so most stay whole.

## Test results

Settings were frozen first (`results/frozen_settings.json`) and nothing was changed afterwards. Intervals are 95% bootstrap intervals that resample the 23 test articles.

### Retrieval: all 3,929 answerable test questions

| System | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 [95% interval] | Answer text in top 5 | Median ms/question |
|---|---|---|---|---|---|---|---|
| R0: TF-IDF | 0.663 | 0.844 | 0.890 | 0.943 | 0.761 [0.720, 0.797] | 0.904 | 1 |
| R1: BM25 | 0.815 | 0.926 | 0.950 | 0.968 | 0.874 [0.843, 0.902] | 0.952 | 1 |
| R2: Dense | 0.676 | 0.857 | 0.907 | 0.949 | 0.775 [0.742, 0.804] | 0.921 | 14 |
| R3: Hybrid | 0.798 | 0.948 | 0.970 | 0.986 | 0.875 [0.848, 0.898] | 0.970 | 16 |
| R4: Hybrid + reranker | 0.902 | 0.974 | 0.981 | 0.989 | 0.937 [0.916, 0.956] | 0.979 | 1,820 |

![Retrieval on test](results/figures/retrieval_test.png)

- **R4 beats BM25** by 0.063 MRR@10 (95% interval 0.050 to 0.078). The price is about 2 seconds per question.
- **Dense search alone loses to BM25** by 0.099 (95% interval 0.076 to 0.119).
- **Fusion alone does not beat BM25 on MRR@10** (difference 0.001, 95% interval -0.011 to 0.015), but finds more gold passages in the top 5 (+0.019, 95% interval 0.013 to 0.027).
- **Rewording is where R4 helps most.** When at most half of a question's words are in the gold passage, MRR@10 is 0.69 for BM25 and 0.87 for R4. When over 75% are, both reach at least 0.97.
- All of these agree with the dev results.

Source: `results/retrieval_test*.csv`. Latency was measured on 50 questions.

### Answers: 150 answerable and 50 unanswerable test questions

| System | Contains a right answer | Token F1 | Unanswerable refused | Answerable wrongly refused | Abstention precision | Abstention F1 | Faithfulness |
|---|---|---|---|---|---|---|---|
| S0: copied sentence | 0.673 [0.570, 0.763] | 0.174 | 0.00 | 0.000 | n/a | 0.000 | 1.000 |
| S1: no passages | 0.053 [0.014, 0.097] | 0.071 | 0.12 | 0.080 | 0.333 | 0.176 | n/a |
| S2: BM25 | 0.560 [0.471, 0.649] | 0.255 | 0.54 | 0.200 | 0.474 | 0.505 | 0.804 |
| S3: R4 | 0.573 [0.480, 0.664] | 0.267 | 0.44 | 0.187 | 0.440 | 0.440 | 0.809 |
| S4: gold passage | 0.633 [0.547, 0.716] | 0.288 | n/a | 0.173 | n/a | n/a | 0.898 |

![Answers on test](results/figures/answers_test.png)

- **Better retrieval did not measurably improve answers.** S3 minus S2 on "contains a right answer" is 0.013 (95% interval -0.026 to 0.059), which includes zero.
- **Why so little?** S2 and S3 were shown the same passage for 165 of the 200 questions. R4 supplied the gold passage for 132 of the 150 answerable questions and BM25 for 126, so only a few answers could change.
- **S3 refused fewer unanswerable questions than S2:** 44% against 54% (difference -0.10, 95% interval -0.205 to -0.020). That is 5 questions out of 50 and one of many comparisons, so treat it as a warning sign. One possible reason, not tested: a more relevant-looking passage tempts the generator to answer.
- **Most errors come from the generator.** Always giving it the gold passage (S4) adds 0.060 over S3 (95% interval 0.028 to 0.092), but still leaves 37% of answers without a right answer.
- **The passages matter.** Without them (S1) the generator is right 5% of the time, so it is not reciting SQuAD from memory.
- **S0 looks good on "contains a right answer"** because it copies whole sentences. Its token F1 is the lowest of the systems that read passages, and it never refuses.

Source: `results/answers_test_*.csv`, `results/answers_test_same_passage.json`.

### Faithfulness (test)

Refusals are not scored. **S4's 0.898 is not comparable with S3's 0.809:** S4 only saw answerable questions. On the 119 questions both answered, the difference is 0.008 (95% interval 0.000 to 0.028). S2 and S3 do not differ either (0.002, 95% interval -0.034 to 0.040).

Correct against faithful, for S3 on the 122 answerable questions it did not refuse:

| | Supported | Not fully supported |
|---|---|---|
| **Contains a right answer** | 82 | 4 |
| **Does not** | 27 | 9 |

So most of S3's wrong answers (27 of 36) are still judged supported: the passage backs the sentence, but the sentence does not answer the question, or the scorer is fooled.

**Agreement with human labels: pending.** 60 test answers with system names hidden are in `labels/test_labels_TODO.csv`, to be labelled by the author. Script 18 then reports accuracy and Cohen's kappa.

Source: `results/faithfulness_test_*.csv`.

### Error analysis (S3, test)

S3 failed on 92 of 200 questions. 40 of them, drawn at random, were read and given one main category.

| Category | Failures | Example |
|---|---|---|
| Failure to abstain | 10 | "What are leukocytes the first arm of?" The passage says *second* arm. S3: "The first arm of the innate immune system is the leukocytes." |
| Wrong refusal | 8 | "Why was Polonia relegated from the country's top flight in 2013?" The passage says why (its "disastrous financial situation"), but S3 refused. |
| Right passage but wrong answer | 7 | "What two fields of theoretical computer science closely mirror computational complexity theory?" S3 repeats the question and names neither. |
| Retrieval miss | 6 | "Who is the primary rival of the Harvard Crimson hockey team?" (Cornell). S3 was shown a passage on the Yale rivalry and answered Yale. |
| Unsupported claim | 5 | "How many combinatory and graph theoretical problems [...] did Karp's paper address?" The passage says 21. S3: "1". |
| Metric or label problem | 4 | "Where did the Tran dynasty rule?" S3: "Vietnam", which the passage supports, but only "Annam" is accepted. |
| Ambiguous question | 0 | None as the main cause. |

- **Only 6 of 40 failures are mainly retrieval's fault.** Most of the rest are the generator's.
- **The faithfulness scorer makes real mistakes.** It gave 0.996 to an answer crediting the Brazilian National Institute of Amazonian Research with a prediction that the passage credits to the Woods Hole Research Center. Both names are in the passage, but the claim is wrong.
- **Are "unanswerable" questions really unanswerable?** In 20 random ones, 1 is answered by another passage ("Who ended the Yuan dynasty?") and 2 are arguably answerable from their own paragraph. This check covered R4's top 3 passages, and the whole corpus only for a few doubtful cases, so it may miss some.

Source: `results/error_analysis_test*.csv`, `results/errors_test_S3_counts.csv`, `results/unanswerable_check_test.csv`.

How each setting was chosen, with all dev results: [docs/development.md](docs/development.md).

## Known limitations

- **The generator is very small.** It often answers when it should refuse, and on test only 46% of S3's answers cite a passage they were shown.
- **The answer sample is small:** 200 test questions, 50 of them unanswerable, so differences of a few points cannot be detected.
- **The faithfulness score has not been validated by a person**, and the error analysis shows it can accept a claim that mixes up two names from the passage.
- **The dataset favours word matching.** Question writers could see the paragraph: on average 62% of a question's words appear in its gold passage, against 16% for a random passage of the same article.
- **The embedding model has seen related data.** `all-MiniLM-L6-v2` lists SQuAD 2.0 among its training data. Only the validation split is used here.
- **One gold passage per question.** Another passage may also contain the answer, and still counts as a miss. For "Who suggested that imperialism was the 'highest' form of capitalism?", R4 ranks first a passage that names Lenin, the right answer, but it is not the labelled one.
- **Some questions make no sense alone**, such as "What is the present-day location of this church?"

## Licence of the data

Passages and questions quoted in `results/`, `labels/` and the notebook come from SQuAD 2.0 (Wikipedia text), CC BY-SA 4.0.
