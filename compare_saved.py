"""Run both released classifiers on the same frozen 20 questions, without loading the RAG stack."""
from pathlib import Path
import argparse
import json
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT=Path(__file__).resolve().parent
def compare():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cfg=json.loads((ROOT/"models/training_settings.json").read_text())
    labels=json.loads((ROOT/"models/label_map.json").read_text())
    ordered=sorted(labels,key=labels.get)
    args=dict(revision=cfg["base_revision"])
    tokenizer=AutoTokenizer.from_pretrained(cfg["encoder_base"],**args)
    base=AutoModelForSequenceClassification.from_pretrained(cfg["encoder_base"],**args,
        num_labels=len(labels),label2id=labels,id2label=dict(enumerate(ordered)))
    model=PeftModel.from_pretrained(base,ROOT/"models/intent_encoder").eval()
    rows=pd.read_csv(ROOT/"data/labelled_requests.csv").query("split=='test'").copy()
    inp=tokenizer(rows.question.tolist(),padding=True,truncation=True,max_length=96,return_tensors="pt")
    with torch.inference_mode():
        enc=[ordered[i] for i in model(**inp).logits.argmax(1).tolist()]
    baseline=joblib.load(ROOT/"models/baseline.joblib")
    rows["baseline"]=baseline.predict(rows.question)
    rows["encoder"]=enc
    scores={k:float(f1_score(rows.topic,rows[k],average="macro")) for k in ["baseline","encoder"]}
    return {"macro_f1":scores,"labels":ordered,"encoder_confusion":confusion_matrix(rows.topic,enc,labels=ordered).tolist(),
            "predictions":rows[["question_id","topic","baseline","encoder"]].to_dict("records")}
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    result=compare()
    p.parse_args().out.write_text(json.dumps(result,indent=2))
    print(result["macro_f1"])
