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

| Metric (answerable questions) | Dev set | Held-out | **All 48** |
|---|---|---|---|
| hit@1: correct page is the top chunk | 27/29 | 10/10 | **37/39 = 94.9%** |
| Citation accuracy: correct page is cited | 28/29 | 10/10 | **38/39 = 97.4%** |
| Answer accuracy, hand-graded | 28/36 = 77.8% | not graded yet | |
| Trap questions correctly refused | 7/7 | 2/2 | **9/9** |

Each answer was checked by hand against the handbook. The reason for each grade is in the `grading_note` column of `results/experiments/*.csv`. To reproduce the numbers, run:

```bash
python eval/summarize.py
```

### Tuning experiments

All runs use the same 36 dev questions.

| Run | Change | hit@1 | Citation acc. | Answer acc. |
|---|---|---|---|---|
| 01 | Baseline: chunk 600, k = 4 | 26/28 | 27/28 | 21/36 (58%) |
| 02 | Chunk 900 (overlap 150) | 27/29 | 28/29 | 22/36 (61%) |
| 03 | Chunk 900 + **k = 6** | 27/29 | 28/29 | 28/36 (78%) |
| 04 | Prompt variant 2 | 27/29 | 28/29 | 26/36 (72%) |
| 05 | nomic task prefixes | 26/28 | 27/28 | 25/36 (69%) |
| 06 | **Gemma 3 4B (final)** | 27/29 | 28/29 | **28/36 (78%)** |

Retrieval-only comparisons:
- `results/chunk_k_comparison.csv`: chunk size × k, scored by whether the key fact appears in the retrieved text
- `results/embedding_comparison.csv`: nomic-embed-text with and without task prefixes, vs. mxbai-embed-large

Larger chunks and k = 6 gave the biggest jump in answer accuracy. Task prefixes and the alternative embedding model didn't help.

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
