"""Score one or more results CSVs.

  python eval/summarize.py results/experiments/06_gemma3_4b_final.csv results/holdout_final.csv

Metrics
  hit@1             expected page is the top retrieved chunk   (answerable questions only)
  citation accuracy expected page is among the cited sources   (answerable questions only)
  answer accuracy   answers graded "yes" by hand               (graded questions only)
  hallucination     answers labelled hallucinated = "yes" by hand: the answer states something
                    the handbook doesn't support for that question (here, all were real handbook
                    facts applied to the wrong policy). Maths slips, incomplete lists and wrong
                    "couldn't find" answers are accuracy errors, not hallucinations.
"""
import sys

import pandas as pd


def yes(col):
    return col.astype(str).str.strip().str.lower().eq("yes")


def summarize(df, name):
    answerable = df[df.expected_source != "none"]
    graded = df[df.answer_correct.astype(str).str.lower().isin(["yes", "no"])]
    hit1, cite = yes(answerable.top1_correct).sum(), yes(answerable.source_correct).sum()
    print(f"\n{name}  ({len(df)} questions, {len(answerable)} answerable)")
    print(f"  hit@1             {hit1}/{len(answerable)} = {hit1 / len(answerable):.1%}")
    print(f"  citation accuracy {cite}/{len(answerable)} = {cite / len(answerable):.1%}")
    if len(graded):
        ok = yes(graded.answer_correct).sum()
        print(f"  answer accuracy   {ok}/{len(graded)} = {ok / len(graded):.1%}")
    else:
        print("  answer accuracy   not graded yet")
    if "hallucinated" in df.columns:
        labelled = df[df.hallucinated.astype(str).str.lower().isin(["yes", "no"])]
        h = yes(labelled.hallucinated).sum()
        print(f"  hallucination     {h}/{len(labelled)} = {h / len(labelled):.1%}")
    else:
        print("  hallucination     not labelled")


files = sys.argv[1:] or ["results/experiments/06_gemma3_4b_final.csv", "results/holdout_final.csv"]
frames = [pd.read_csv(f) for f in files]
for f, df in zip(files, frames):
    summarize(df, f)
if len(frames) > 1:
    summarize(pd.concat(frames, ignore_index=True), "COMBINED")
