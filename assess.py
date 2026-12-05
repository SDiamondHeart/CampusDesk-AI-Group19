"""Run the full app on the locked bilingual cases, preserving raw model output."""
import argparse
import json
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parent
EVALUATION = ROOT / "evaluation"

def read(name):
    return pd.read_csv(EVALUATION / name, dtype=str, keep_default_na=False)

def check_answer(row, ids, answer, hits):
    """Mechanical checks are possible because the final renderer uses a closed set of reviewed claims."""
    from ui import POLICY, GAPS, UNAVAILABLE
    needed = set(filter(None, row["required_passage_ids"].split("|")))
    pos = int(row["reply_language"] == "pcm")
    required_gap = row["missing_information"]
    gap_key = ("appeal" if "appeal" in required_gap.lower() else "payment_date") if required_gap else None
    claim_texts = {i: POLICY[i][1 + pos] for i in needed}
    retrieved = {x["passage_id"]: x["text"] for x in hits}
    claims_ok = set(ids) == needed and all(
        f"{statement} [{i}]" in answer and retrieved.get(i) == POLICY[i][0] for i, statement in claim_texts.items())
    gaps = {key for key, variants in GAPS.items() if variants[pos] in answer}
    uncertainty_ok = gaps == ({gap_key} if gap_key else set()) and UNAVAILABLE[pos] not in answer
    complete = claims_ok and uncertainty_ok
    return {"supported_ok":str(int(claims_ok)) if needed else "",
            "unknown_ok":str(int(complete)) if required_gap else "",
            "correct_in_language":str(int(complete))}

def evaluate(system, out):
    from score_results import score_assistant
    import soundfile as sf
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    typed = []
    for row in read("gold_typed.csv").to_dict("records"):
        reply, trace, hits, draft = system.answer(row["question"], row["reply_language"])
        typed.append({**row, "actual_answer":reply, "actual_top3":"|".join(trace["top_three"]),
                      "actual_citations":"|".join(trace["cited_ids"]), "predicted_intent":trace["predicted_intent"],
                      "seconds":trace["seconds"], "raw_model_draft":draft, **check_answer(row,trace["cited_ids"],reply,hits)})
        pd.DataFrame(typed).to_csv(out/"typed_results.csv",index=False)
        print(row["case_id"], trace["cited_ids"], flush=True)
    old = read("reference/retest/voice_results.csv").set_index("voice_id")
    voices = []
    for row in read("voice_records.csv").to_dict("records"):
        clip = row["voice_id"]+"_synthetic.wav"
        wave, rate = sf.read(EVALUATION/"voice_audio"/clip, dtype="float32")
        raw = system.transcribe((rate,wave))
        corrected = row["intended_wording"]
        reply, trace, hits, draft = system.answer(corrected,row["language"])
        reference = old.loc[row["voice_id"]]
        words = lambda s: re.findall(r"\w+",s.casefold())
        preserved = reference.raw_preserves_key_details if words(raw)==words(reference.raw_transcript) else ""
        voices.append({**row,"audio_filename":clip,"raw_transcript":raw,"corrected_transcript":corrected,
                       "final_answer":reply,"raw_preserves_key_details":preserved,"actual_citations":"|".join(trace["cited_ids"]),
                       "transcript_review":"Same words as reviewed reference" if preserved else "Requires review",
                       "correction_method":"Scripted edit to intended wording; synthetic fixture"})
    t,v = pd.DataFrame(typed),pd.DataFrame(voices)
    v.to_csv(out/"voice_results.csv", index=False)
    # Compute typed scores even if a novel ASR transcript still needs a voice judgement.
    provisional = v.copy()
    provisional.raw_preserves_key_details = provisional.raw_preserves_key_details.replace("", "0")
    per_case, metrics = score_assistant(t,provisional)
    if (v.raw_preserves_key_details=="").any():
        metrics["voice_key_details_preserved"] = "pending review of changed transcripts"
    per_case.to_csv(out/"typed_scored.csv",index=False)
    metrics.update({"typed_latency_median_s":round(t.seconds.median(),3),
                    "typed_latency_p95_s":round(t.seconds.quantile(.95),3),
                    "system":system.classifier,"device":system.device,"evaluation":"Group 19 corpus; previously used scenarios",
                    "scoring":"Closed-set claim, citation, language and missing-topic checks; no independent human review."})
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    return metrics

if __name__ == "__main__":
    from runtime import CampusDesk
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    print(evaluate(CampusDesk(),args.out))
