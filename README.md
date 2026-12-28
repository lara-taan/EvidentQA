# EvidentQA — Retrieval-Augmented QA with Faithfulness Checking

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.27-FFD21E)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)
[![Dataset: SQuAD 2.0](https://img.shields.io/badge/Dataset-SQuAD_2.0-555555)](https://huggingface.co/datasets/rajpurkar/squad_v2)

EvidentQA answers questions from a document collection, then checks whether each answer is supported by the passage it came from.

A basic RAG chatbot retrieves text, generates an answer, and leaves the user to trust it. EvidentQA adds three things:

- **It verifies.** A natural language inference (NLI) model scores every answer sentence against the evidence, and the demo warns when support is missing.
- **It can refuse.** The generator is told to abstain when the passage does not contain the answer, and refusals are measured separately.
- **It is measured stage by stage.** Five retrievers and five end-to-end systems are compared on held-out articles, to show *where* the pipeline fails.

**[Try it online](https://evident-question-answering.streamlit.app/)** (saved results) · **[Run the full demo](#installation-and-usage)**

**Contents:** [Key results](#key-results) · [Features](#key-features) · [Architecture](#system-architecture) · [Demo](#demo) · [Tech stack](#technology-stack) · [Method](#dataset-and-methodology) · [Results](#experimental-results) · [Limitations](#error-analysis-and-limitations) · [Setup](#installation-and-usage)

## Key results

| Question | Finding on the held-out test set |
|---|---|
| Does combining retrievers help? | **Recall@1 rises from 81.5% (BM25) to 90.2%** with hybrid retrieval and reranking, on 3,929 questions. Gain: 8.7 points, 95% CI 6.9 to 10.6. |
| Does better retrieval give better answers? | **Not measurably.** Responses containing a gold answer: 57.3% against 56.0% with BM25 (150 questions). The CI of the difference includes zero. |
| What limits the system? | **The 0.5B-parameter generator.** Even when handed the correct passage, only 63.3% of its responses contain a gold answer. |
| Does the faithfulness check work? | **On controlled dev cases, mostly.** It accepted 50 of 50 copied sentences and rejected 47 of 50 answers paired with an unrelated article. |

## Key features

- **Hybrid retrieval.** A custom BM25 on sparse matrices and dense embeddings, merged with reciprocal rank fusion.
- **Cross-encoder reranking.** The 20 best candidates are re-read together with the question, and the best one goes to the generator.
- **NLI faithfulness check.** Each answer sentence is compared with single sentences and neighbouring sentence pairs from the evidence. The score is the share of supported sentences.
- **Systematic evaluation.** Lexical, closed-book and oracle-passage baselines, with paired bootstrap confidence intervals that resample whole articles.
- **Controlled test run.** Settings are tuned on dev and then fingerprinted. The test scripts refuse to run if the settings or core code change.
- **Your own documents.** The demo can index PDF, TXT and Markdown files, in memory only.

## System architecture

```mermaid
flowchart TD
    Q([Question]) --> BM25["BM25<br/>lexical search"]
    Q --> DENSE["Dense search<br/>all-MiniLM-L6-v2"]
    CORPUS[("1,204 Wikipedia passages<br/>or uploaded files")] --> BM25
    CORPUS --> DENSE
    BM25 -->|top 100| RRF["Reciprocal rank fusion"]
    DENSE -->|top 100| RRF
    RRF -->|top 20| CE["Cross-encoder reranker<br/>ms-marco-MiniLM-L6-v2"]
    CE -->|top passage| GEN["Generator<br/>Qwen2.5-0.5B-Instruct"]
    GEN -->|not enough evidence| REF([Refusal, not scored])
    GEN -->|answer| NLI["Faithfulness check<br/>nli-deberta-v3-small"]
    CE -->|same passage as evidence| NLI
    NLI --> OUT([Answer, evidence and support score])
```

**Design decisions**

- **Fuse ranks, not scores.** BM25 scores and cosine similarities are on different scales; ranks are comparable.
- **Rerank only 20 candidates.** A cross-encoder is more precise but slow: about 1.8 s per question, against 16 ms for hybrid search alone.
- **Give the generator one passage.** On dev, one and three passages scored within one question of each other, so the cheaper setting was kept. This tie rule was added after seeing the dev scores.
- **No vector database.** With 1,204 passages, exact search in NumPy takes milliseconds.

## Demo

The full Streamlit app shows the answer, its evidence, the retrieval scores and the faithfulness check, and lets you switch between all five retrievers.

**[Try it online](https://evident-question-answering.streamlit.app/)** (saved results): browse the 200 test questions with their answers, evidence and faithfulness scores. It runs no model, and may take a moment to wake up.

**Full demo:** to ask your own questions or upload documents, [run the app on your computer](#installation-and-usage).

### An unsupported answer is flagged

The question asks about the "Paris School Of Business", but the passage describes the University of Chicago's Booth School. The generator mixes them up, and the check catches it.

<img src="docs/demo-unsupported.png" width="760" alt="Full page of the demo: the answer is flagged as not supported, with a faithfulness score of 0%">

### A supported answer

<img src="docs/demo-supported.png" width="760" alt="Full page of the demo: the answer is supported by its passage, with a faithfulness score of 100%">

## Technology stack

| Area | Tools |
|---|---|
| Models (pretrained, not fine-tuned) | `all-MiniLM-L6-v2` (embeddings), `ms-marco-MiniLM-L6-v2` (reranker), `Qwen2.5-0.5B-Instruct` (generator), `nli-deberta-v3-small` (faithfulness) |
| Machine learning | PyTorch, Hugging Face Transformers, Sentence Transformers |
| Retrieval and evaluation | NumPy, SciPy, scikit-learn, NLTK, pandas |
| Application | Streamlit, pypdf |
| Quality and reporting | pytest (51 tests), Matplotlib, Jupyter |

## Dataset and methodology

**Data:** the validation split of [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) (English, CC BY-SA 4.0): 11,873 questions on 1,204 unique Wikipedia passages. Cleaning removed 22 repeated or contradictory questions. About half of the questions cannot be answered from their passage, which makes it possible to test refusals.

| Split | Articles | Passages | Answerable | Unanswerable | Used for |
|---|---|---|---|---|---|
| Dev | 12 | 433 | 1,985 | 2,234 | Choosing every setting |
| Test | 23 | 771 | 3,929 | 3,703 | One final measurement |

- **No leakage between splits.** Whole articles go to dev or test, and automated checks confirm that no article, passage or question is shared.
- **Realistic search.** Every question searches all 1,204 passages, not only those of its split.
- **Retrieval** is scored on all 3,929 answerable test questions, with Recall@k and MRR@10. Each question has one gold passage, so Recall@k is a hit rate.
- **Answers** are scored on a fixed random sample of 200 test questions: 150 answerable and 50 unanswerable.
- **Uncertainty:** 95% bootstrap intervals, resampling articles because questions from one article are related.

## Experimental results

### Retrieval: 3,929 test questions

| Retriever | Recall@1 [95% CI] | Recall@5 | MRR@10 [95% CI] | Median latency |
|---|---|---|---|---|
| R0: TF-IDF | 0.663 [0.613, 0.708] | 0.890 | 0.761 [0.720, 0.797] | 1 ms |
| R1: BM25 | 0.815 [0.775, 0.851] | 0.950 | 0.874 [0.843, 0.902] | 1 ms |
| R2: Dense | 0.676 [0.634, 0.714] | 0.907 | 0.775 [0.742, 0.804] | 14 ms |
| R3: Hybrid | 0.798 [0.765, 0.829] | 0.970 | 0.875 [0.848, 0.898] | 16 ms |
| **R4: Hybrid + reranker** | **0.902** [0.872, 0.928] | **0.981** | **0.937** [0.916, 0.956] | 1,820 ms |

- **The gain comes from reranking.** Fusion alone does not beat BM25 on MRR@10, but it puts more gold passages in the top 5, which gives the reranker better candidates.
- **Reworded questions benefit most.** When at most half of a question's words appear in the gold passage, MRR@10 rises from 0.69 (BM25) to 0.87 (R4).

### End-to-end answers: 150 answerable and 50 unanswerable test questions

| System | Contains a gold answer [95% CI] | Token F1 | Unanswerable refused | Answerable refused | Faithfulness |
|---|---|---|---|---|---|
| S0: BM25, copies a sentence | 0.673 [0.570, 0.763] | 0.174 | 0.00 | 0.000 | 1.000 |
| S1: generator, no passages | 0.053 [0.014, 0.097] | 0.071 | 0.12 | 0.080 | n/a |
| S2: BM25 + generator | 0.560 [0.471, 0.649] | 0.255 | 0.54 | 0.200 | 0.804 |
| **S3: R4 + generator (full system)** | 0.573 [0.480, 0.664] | 0.267 | 0.44 | 0.187 | 0.809 |
| S4: gold passage + generator (oracle) | 0.633 [0.547, 0.716] | 0.288 | n/a | 0.173 | 0.898 |

- **Retrieved evidence matters.** Without passages (S1), only 5% of responses contain a gold answer.
- **Better retrieval barely changes the answers.** S3 minus S2 is 0.013 (95% CI -0.026 to 0.059). Both were shown the same passage for 165 of 200 questions.
- **S0 scores high because it copies whole sentences.** A long sentence is more likely to contain the answer, but its token F1 is lower and it never refuses.
- **Faithfulness is the automatic score, with refusals left out.** S4 only sees answerable questions, so its score is not directly comparable with S3's.

### Faithfulness check: controlled dev cases

| Case | Expected | Judged supported |
|---|---|---|
| Sentence copied from the passage (50) | Accept | 100% |
| Answer paired with an unrelated article (50) | Reject | 6% |
| Copied sentence with one number changed (26) | Reject | 12% |

These cases are artificial, with a known right verdict. They show that the check behaves sensibly, not how accurate it is on real answers.

Full tables: [test results](docs/results.md) · [development results](docs/development.md)

## Error analysis and limitations

**The generator is the bottleneck.** The oracle system S4 removes retrieval errors by always supplying the gold passage. This adds 6.0 points over S3 (95% CI 2.8 to 9.2), but still leaves 36.7% of responses without a gold answer. S3 failed on 92 of the 200 questions, meaning no gold answer, or an answer to an unanswerable question:

| What happened | Failures |
|---|---|
| Unanswerable question, but it answered | 28 |
| Gold passage shown, wrong answer | 27 |
| Gold passage shown, refused | 21 |
| Gold passage not shown | 16 |

**Known limitations**

- **Refusing is weak.** S3 refuses only 44% of unanswerable questions.
- **The faithfulness check is automatic and can be fooled.** It gave 0.996 to an answer that credited the wrong research institute, because both names were in the passage.
- **Supported does not mean correct.** Of 36 S3 answers without a gold answer, 27 were still judged supported.
- **The answer sample is small,** so differences of a few points cannot be detected.
- **SQuAD favours word matching,** and the embedding model lists SQuAD 2.0 among its training data.
- **Uploaded documents are not evaluated.** All scores come from Wikipedia passages.

## Installation and usage

Requires Python 3.11 and Git. Tested on Windows 10, CPU only. The commands are for PowerShell; on macOS or Linux (not tested), replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

**1. Clone and install**

```powershell
git clone https://github.com/lara-taan/EvidentQA.git
cd EvidentQA
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Prepare the data**

```powershell
.\.venv\Scripts\python.exe scripts/01_prepare_data.py
```

**3. Run the demo.** The first start downloads about 1.7 GB of models. A question then takes about 10 to 20 seconds.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Run the tests**

```powershell
.\.venv\Scripts\python.exe -m pytest
```

**Explore the results without running any model:** open [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb).

### Reproduce the experiments

Run the numbered scripts from the project folder. Settings and the random seed (42) are in [`config.yaml`](config.yaml). Long scripts save their progress and can be resumed.

| Scripts | Stage | Time on a 2-core laptop |
|---|---|---|
| `01`-`02` | Prepare and explore the data | Minutes |
| `03`-`06` | Tune and compare retrievers on dev | `05` is slow: about 2 s per question |
| `07`-`12` | Tune generation and check the faithfulness scorer on dev | `08` and `09`: about an hour each |
| `13`-`17` | Freeze settings, run test, compute intervals, export samples | `14`: about 70 minutes; `15`: about 3 hours |
| `18`-`20` | Compare with your own labels (optional), result details, data for the online app | Seconds |

- **The frozen test run is included.** Script `13` therefore stops on purpose, and `14` reuses the saved answers. To generate them again, delete `results/answers_test.jsonl` first.
- **Quick check:** add `--quick` to scripts `14` to `17`, in that order, to run the pipeline on a few dev questions without touching the test results.
- **Arguments:** `07` needs a model size and a count, for example `07_time_generator.py small 10`. `12` and `18` are optional and need labels that you fill in.

## Repository structure

```text
EvidentQA/
├── app.py              Streamlit demo
├── uploads.py          Reads and indexes uploaded documents
├── online/             Small app that shows the saved test answers (no models)
├── config.yaml         Models, settings and random seed
├── src/                Retrieval, generation, faithfulness, metrics
├── scripts/            Experiment stages 01 to 20
├── tests/              Unit tests
├── notebooks/          Walkthrough of the saved results
├── results/            Metrics, raw answers and figures
└── docs/               Detailed test and development results
```

## Future improvements

- **Test a larger generator.** The same oracle setup would show how much of the gap it closes.
- **Improve refusals,** for example by calibrating them with retrieval and NLI scores.
- **Strengthen the faithfulness check** against swapped names and changed numbers.
- **Evaluate uploaded documents** with a small labelled set.

## Data licence

Passages and questions quoted in `results/`, `online/` and the notebook come from SQuAD 2.0 (Wikipedia text), licensed under CC BY-SA 4.0.
