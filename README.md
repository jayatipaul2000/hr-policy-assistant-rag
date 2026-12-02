# HR Policy Assistant: a local RAG chatbot with cited sources

A fully local retrieval-augmented generation (RAG) assistant that answers employee HR questions about time off, leave, benefits, expenses and travel. Answers come from **GitLab's public Team Handbook**, and every answer **cites the handbook page it used**. If the answer isn't in the handbook, the assistant says so instead of guessing.

**Stack:** Python · LangChain · Ollama (Gemma 3 4B, nomic-embed-text) · in-memory vector store · Streamlit

## How it works

```
Handbook pages (data/*.md)
   → split into 900-character chunks (150 overlap)
   → embedded with nomic-embed-text → vector store
Question
   → embed → retrieve the top-6 chunks
   → Gemma 3 4B answers ONLY from those chunks, with a "couldn't find it" fallback
   → answer + cited source pages
```

Everything runs on your own machine through Ollama, so no data leaves the laptop.

## Evaluation

I built a **48-question evaluation set**:
- **36 development questions:** everyday wording, country-specific policies, multi-step reasoning, plus 7 trap questions whose answers are not in the handbook
- **12 held-out questions:** written after tuning and run once

| Metric | Dev set (36) | Held-out (12) | **All 48** |
|---|---|---|---|
| Retrieval hit@1: correct page is the top chunk (answerable questions) | 27/29 | 10/10 | **37/39 = 95%** |
| Citation accuracy: correct page is among the cited sources (answerable questions) | 28/29 | 10/10 | **38/39 = 97%** |
| Answer accuracy, hand-graded | 28/36 = 78% | 11/12 = 92% | **39/48 = 81%** |
| Hallucination rate: answer states something the handbook doesn't support for that case | 5/36 | 0/12 | **5/48 = 10%** |
| Trap questions correctly refused | 7/7 | 2/2 | **9/9** |

**How it was graded:**
- Every answer was checked by hand against the handbook. The reason for each grade is in the `grading_note` column of `results/experiments/06_gemma3_4b_final.csv` and `results/holdout_final.csv`.
- The held-out set was run once, after all settings were frozen. Its questions are mostly single-fact lookups, so they are easier than the dev set. That's why its score is higher.
- **All 5 hallucinations were misattributions.** The model applied a real handbook fact to the wrong policy (e.g. answering a military-pay question with the sick-time pay rule). It never invented a policy, and every out-of-scope question was refused.
- Maths slips, incomplete lists and wrong "couldn't find" answers count as accuracy errors, not hallucinations.

**Limitations:**
- The test set is small: one held-out question is worth about 8 points.
- There was a single grader.
- The system cites every page its 6 chunks came from, so citation *precision* is lower: about 55–63% of the cited pages are the answering page.

The hallucination labels are in the `hallucinated` column of both files. To recompute all four metrics, run:

```bash
python eval/summarize.py
```

### Tuning experiments

All runs use the same 36 dev questions and, unless noted, Llama 3.2 3B with the original short prompt. Runs are listed in the order they were done.

| Run (file) | Change | hit@1 | Citation acc. | Answer acc. |
|---|---|---|---|---|
| 01 | Baseline: chunk 600, k = 4, first copy of the handbook pages | 26/28 | 27/28 | 21/36 (58%) |
| 05 | Re-copied pages (expanded hidden sections, new benefits page) **and** nomic task prefixes | 26/28 | 27/28 | 25/36 (69%) |
| 02 | Chunk 900, k = 4 | 27/29 | 28/29 | 22/36 (61%) |
| 03 | Chunk 900, **k = 6** | 27/29 | 28/29 | 28/36 (78%) |
| 04 | 11-rule prompt (v2) instead of the short prompt | 27/29 | 28/29 | 26/36 (72%), so the short prompt was kept |
| 06 | **Gemma 3 4B** instead of Llama 3.2, final set-up | 27/29 | 28/29 | **28/36 (78%)**, a tie with Llama 3.2 |

Notes:
- Run 05 changed two things at once. Most of its gain came from the better page text, not the prefixes.
- Chunk 600 / k = 4 on the re-copied pages scored 25/36, the reference point for runs 02–03. That file isn't included.
- From run 05 on, one question became answerable after the benefits page was added, so the answerable count goes from 28 to 29.

Retrieval-only comparisons:
- `results/chunk_k_comparison.csv`: chunk size × k, scored by whether the key fact appears in the retrieved text
- `results/embedding_comparison.csv`: nomic-embed-text with and without task prefixes, vs. mxbai-embed-large

**Findings:**
- Larger chunks with k = 6 gave the biggest jump in answer accuracy.
- Better retrieval didn't always mean better answers: 900/k = 4 retrieved more key facts than the 600/k = 4 set-up but answered fewer questions correctly.
- A longer, rule-heavy prompt made the small model worse.
- Task prefixes and the larger mxbai embedding model didn't improve retrieval.

**Common failure modes:**
- Mixing up similar policies, e.g. sick time vs. military leave
- Simple arithmetic slips
- Answers that need comparing two policies

## Run it

```bash
# 1. Install Ollama (ollama.com), then pull the models
ollama pull gemma3:4b
ollama pull nomic-embed-text

# 2. Install Python packages and build the index
pip install -r requirements.txt
python build_index.py

# 3. Chat
streamlit run app.py        # web app
python rag.py               # or in the terminal

# 4. Evaluate
python evaluate.py                                                    # dev set -> results/results_new.csv
python evaluate.py --questions eval/holdout_questions.csv --out results/holdout_new.csv
```

## Repository layout

```
├── rag.py               # retrieval + answer generation (final config lives here)
├── build_index.py       # chunk, embed and save the vector store
├── app.py               # Streamlit chat UI
├── evaluate.py          # run a question set, auto-score retrieval
├── eval/
│   ├── test_questions.csv      # 36 dev questions + expected source page
│   ├── holdout_questions.csv   # 12 held-out questions + answer key
│   └── summarize.py            # computes the metrics above
├── results/             # every experiment's outputs, with grading notes
├── notebooks/           # step-by-step build + experiment notebook
└── data/                # GitLab Handbook pages
```

## Data and licence

`data/` contains selected HR pages from the [GitLab Team Handbook](https://handbook.gitlab.com), © GitLab Inc., licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They are used here unchanged, apart from conversion to Markdown. This is a demo built on public data; it isn't affiliated with GitLab.
