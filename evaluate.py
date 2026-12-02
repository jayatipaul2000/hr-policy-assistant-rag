"""Run a question set through the assistant and save the results.

  python evaluate.py                                 # 36-question test set
  python evaluate.py --questions eval/holdout_questions.csv --out results/holdout_new.csv

Retrieval columns are filled automatically:
  top1_correct   - the expected page is the #1 retrieved chunk
  source_correct - the expected page is among the cited sources
For questions with expected_source = "none" (not in the handbook) these are "n/a".
Fill in `answer_correct` (yes/no) by hand after reading each answer, then run
`python eval/summarize.py <file>` for the scores.
"""
import argparse

import pandas as pd

from rag import ask, get_llm, load_store, retrieve

parser = argparse.ArgumentParser()
parser.add_argument("--questions", default="eval/test_questions.csv")
parser.add_argument("--out", default="results/results_new.csv")
args = parser.parse_args()

store, llm = load_store(), get_llm()
qs = pd.read_csv(args.questions)
rows = []
for i, q in enumerate(qs.itertuples(), 1):
    print(f"[{i}/{len(qs)}] {q.question}")
    answer, sources, docs = ask(q.question, store, llm)
    top1 = docs[0].metadata["source"]
    if q.expected_source == "none":
        top1_ok = source_ok = "n/a"
    else:
        top1_ok = "yes" if top1 == q.expected_source else "no"
        source_ok = "yes" if q.expected_source in sources else "no"
    rows.append({"question": q.question, "expected_source": q.expected_source,
                 "top1_source": top1, "top1_correct": top1_ok,
                 "retrieved_sources": ", ".join(sources), "source_correct": source_ok,
                 "model_answer": answer, "answer_correct": ""})

pd.DataFrame(rows).to_csv(args.out, index=False)
print(f"Saved {args.out}. Now fill in the answer_correct column.")
