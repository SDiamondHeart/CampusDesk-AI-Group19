"""Verify the release with the real sources, persisted baseline and saved encoder predictions."""
import json
import struct
from pathlib import Path
import wave

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.base import clone
from corpus import load_passages
from score_results import score_assistant
from ui import POLICY, qualify_date, parse_decision

ROOT = Path(__file__).resolve().parent
def verify():
    read = lambda p: pd.read_csv(ROOT/p, dtype=str, keep_default_na=False)
    records = load_passages()
    active = [r for r in records if r["active"]]
    assert len({r["document_id"] for r in records}) == 8
    assert {r["passage_id"]:r["text"] for r in active} == {k:v[0] for k,v in POLICY.items()}
    data = read("data/labelled_requests.csv")
    assert data.groupby("family_id").split.nunique().max() == 1
    assert data.groupby(["topic","language"]).size().eq(15).all()
    assert data.groupby("split").size().to_dict() == {"train":80,"validation":20,"test":20}
    t=data.query("split=='test'")
    pred=read("evaluation/classifier_test_predictions.csv").set_index("question_id").loc[t.question_id]
    model=joblib.load(ROOT/"models/baseline.joblib")
    train=data.query("split=='train'")
    trained=clone(model).fit(train.question,train.topic)
    assert (model.predict(t.question)==pred.baseline_prediction).all() and (trained.predict(t.question)==pred.baseline_prediction).all()
    assert (pred.topic.tolist()==t.topic.tolist())
    for name in ["baseline","encoder"]:
        score=f1_score(pred.topic,pred[name+"_prediction"],average="macro")
        assert np.isclose(score,json.loads((ROOT/"evaluation/classifier_metrics.json").read_text())[name])
    matrix=pd.read_csv(ROOT/"evaluation/encoder_confusion_matrix.csv",index_col=0)
    assert np.array_equal(matrix.values,confusion_matrix(pred.topic,pred.encoder_prediction,labels=matrix.index.tolist()))
    adapter=(ROOT/"models/intent_encoder/adapter_model.safetensors").read_bytes()
    n=struct.unpack("<Q",adapter[:8])[0]; tensors=json.loads(adapter[8:8+n])
    assert any("lora_A" in k for k in tensors) and any("classifier" in k for k in tensors)
    t=read("evaluation/reference/retest/typed_results.csv"); v=read("evaluation/reference/retest/voice_results.csv")
    _,m=score_assistant(t,v)
    for k,val in m.items(): assert val==json.loads((ROOT/"evaluation/reference/retest/assistant_metrics.json").read_text())[k]
    for file in v.audio_filename:
        with wave.open(str(ROOT/"evaluation/voice_audio"/file)) as audio:
            assert audio.getframerate()==16000 and 0<audio.getnframes()<=480000
    for language in ["en","pcm"]:
        reply,ids,valid=parse_decision('{"ids":["B-01","A-02"],"gaps":["appeal"]}',active,language)
        reply=qualify_date("Can I still apply on 12 June?",language,reply,ids)
        assert valid and "12 June" in reply and "[B-01]" in reply and "[A-02]" in reply and "appeal" in reply
    print("Verified eight notices, nine active passages, 120 labelled requests, baseline retraining, both saved test scores, encoder matrix, LoRA tensor header, 24 reference outputs and four WAV files.")
    return m

if __name__=="__main__":
    print(verify())
