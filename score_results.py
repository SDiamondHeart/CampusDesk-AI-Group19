"""Recompute evaluation counts from adjudicated case rows."""
from pathlib import Path
import json
import pandas as pd
LANGUAGES=["en","pcm"]
template_types=["direct"]*5 + ["two_source"]*3 + ["partial"]*2 + ["unknown"]*2

from collections import Counter


def pipe_ids(value):
    return {part.strip() for part in value.split("|") if part.strip()}


def human_count(values):
    if not values.isin(["0", "1"]).all():
        raise ValueError(f"Fill every applicable {values.name} with 0 or 1.")
    return int(values.astype(int).sum())


def score_assistant(typed, voice):
    if len(typed) != 24 or typed["case_id"].nunique() != 24:
        raise ValueError("Expected 24 unique typed cases.")
    pair_kinds = []
    for _, pair in typed.groupby("pair_id"):
        if len(pair) != 2 or set(pair["reply_language"]) != set(LANGUAGES) or pair["case_type"].nunique() != 1:
            raise ValueError("Every scenario needs one type and two language versions.")
        pair_kinds.append(pair["case_type"].iloc[0])
    if Counter(pair_kinds) != Counter(template_types):
        raise ValueError("Check the breakdown of the 12 scenarios.")
    if typed["actual_answer"].str.strip().eq("").any():
        raise ValueError("Record an answer for each typed test.")
    supported = typed[typed["case_type"].ne("unknown")].copy()
    gaps = typed[typed["case_type"].isin(["partial", "unknown"])]
    partial = typed[typed["case_type"].eq("partial")]
    if (partial["unknown_ok"].eq("1") & partial["supported_ok"].ne("1")).any():
        raise ValueError("A partial case must answer its supported part to pass unknown handling.")
    recall = []
    for row in supported.itertuples():
        required = pipe_ids(row.required_passage_ids)
        retrieved = pipe_ids(row.actual_top3)
        if not required or len(retrieved) > 3:
            raise ValueError(f"Check passage IDs in {row.case_id}.")
        recall.append(len(required & retrieved) / len(required))
    human_count(typed["correct_in_language"])
    correct_pairs = int(typed.groupby("pair_id")["correct_in_language"].apply(lambda scores: scores.eq("1").all()).sum())
    if Counter(voice["language"]) != Counter({"en": 2, "pcm": 2}):
        raise ValueError("Record two clips per language.")
    case_languages = typed.set_index("case_id")["reply_language"]
    if not voice["typed_case_id"].map(case_languages).eq(voice["language"]).all():
        raise ValueError("Each voice record needs a final typed case ID in the same language.")
    per_case = typed.copy()
    per_case["recall_at_3"] = pd.Series(recall, index=supported.index, dtype="Float64")
    return per_case, {
        "evidence_recall_at_3": sum(recall) / len(recall),
        "supported_answers": f"{human_count(supported['supported_ok'])}/20",
        "unknown_handling": f"{human_count(gaps['unknown_ok'])}/8",
        "correct_bilingual_pairs": f"{correct_pairs}/12",
        "voice_key_details_preserved": f"{human_count(voice['raw_preserves_key_details'])}/4",
    }



def main():
    import argparse
    parser=argparse.ArgumentParser(description="Recompute a reviewed evaluation folder")
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).resolve().parent/"evaluation/reference/retest")
    work=parser.parse_args().folder
    typed=pd.read_csv(work/"typed_results.csv",dtype=str,keep_default_na=False)
    voice=pd.read_csv(work/"voice_results.csv",dtype=str,keep_default_na=False)
    per_case, metrics=score_assistant(typed,voice)
    elapsed=pd.to_numeric(typed["seconds"])
    metrics.update({"typed_latency_median_s":round(float(elapsed.median()),3),
                    "typed_latency_p95_s":round(float(elapsed.quantile(.95)),3),
                    "voice_fixture":"Synthetic speech; not a human-accent validation.",
                    "scoring":"Evidence recall and latency computed; answer quality and transcript preservation reviewed case by case against the rubric; not independently human-rated."})
    per_case.to_csv(work/"typed_scored.csv",index=False)
    (work/"assistant_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2))
if __name__=="__main__":
    main()
