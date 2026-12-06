"""Runtime shared by the local Gradio app, Colab and reproducible evaluation."""
import json
import os
from math import gcd
from pathlib import Path
import re
import time

import joblib
import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, pipeline

from ui import build_interface, parse_decision, qualify_date

ROOT = Path(__file__).resolve().parent
NOTICE_DIR = ROOT / "data/notices"
GENERATOR = "Qwen/Qwen2.5-0.5B-Instruct"
RETRIEVER = "intfloat/multilingual-e5-small"
SPEECH = "openai/whisper-tiny"
RUNTIME_REVISIONS = json.loads((ROOT/"models/runtime_revisions.json").read_text()) if (ROOT/"models/runtime_revisions.json").exists() else {}
# Course/demo policy terms; boosts are modest and never exclude a document.
ALIASES = {
    "B-01": r"deadline|cut.?off|closing date|last day|new date|real date|final date|last date|14 june|10 june|go close|day application|(?:when|wen).{0,35}(?:close|shut)|(?:final|last|closing) (?:bursary |application )?date",
    "A-02": r"attach|which papers?|which documents?|wetin .{0,22} attach|required (?:papers?|documents?)|supporting documents",
    "C-01": r"part.time|full.time|undergrad|enrol|another college",
    "D-01": r"\b[1-4]00 level\b|study.level",
    "E-01": r"screenshot|different proof|bank transfer|bank app",
    "F-01": r"application (?:fee|charge|cost)|fee to apply|pay to apply|apply.{0,12} free",
    "F-02": r"(?:id|card).{0,38}(?:replace|replacement|another one|another).{0,20}|(?:replace|replacement|loss|lost).{0,28}(?:id|card)|how much.{0,20}(?:new|another) (?:id|card)",
    "G-01": r"bursary tab|which tab|printed|drop.off|drop my form|physical|specific portal tab",
    "H-01": r"(?:receipt.{0,35}(?:loss|missing|lost|disappear|get another))|(?:lost|missing).{0,18}receipt|accounts desk|which desk",
}
GAP_CUES = {
    "appeal": r"\bappeal(?:s|ing)?\b",
    "payment_date": r"\b(?:when|wen) (?:will they |dem (?:go |dey )?|they (?:go )?)pay\b|\b(?:award|money).{0,26}(?:arrive|enter|be paid)|\bhow long.{0,32}(?:award|money)|\bdisburse",
}
ROUTING = {
    "B-01": "deadline", "A-02": "documents", "C-01": "eligibility", "D-01": "eligibility",
    "E-01": "documents", "F-01": "fees", "F-02": "fees", "G-01": "documents", "H-01": "documents"
}

def configured(key, model):
    # Local caches are optional; the same pinned public models can be loaded in Colab.
    return os.getenv(f"CAMPUS_{key.upper()}_PATH", model)

def model_kwargs(key):
    revision=RUNTIME_REVISIONS.get(key,{}).get("revision")
    return {"revision":revision} if revision else {}

from corpus import load_passages

def read_passages():
    return [row for row in load_passages() if row["active"]]

class CampusDesk:
    def __init__(self, classifier="auto"):
        torch.set_num_threads(int(os.getenv("CAMPUS_THREADS","4")))
        self.device=os.getenv("CAMPUS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        model_info=ROOT/"models/deployment_choice.json"
        self.classifier=(json.loads(model_info.read_text())["classifier"] if model_info.exists() else "baseline") if classifier=="auto" else classifier
        self.rows=read_passages()
        self.label_map=dict(enumerate(["deadline","eligibility","documents","fees"]))
        models=ROOT/"models"
        if self.classifier=="lora":
            from peft import PeftModel
            settings=json.loads((models/"training_settings.json").read_text())
            labels=json.loads((models/"label_map.json").read_text())
            self.label_map={i:label for label,i in labels.items()}
            base=AutoModelForSequenceClassification.from_pretrained(
                configured("encoder",settings["encoder_base"]),revision=settings["base_revision"],
                num_labels=4,id2label=self.label_map,label2id=labels,use_safetensors=True)
            self.intent_model=PeftModel.from_pretrained(base,models/"intent_encoder").eval()
            self.intent_tokenizer=AutoTokenizer.from_pretrained(configured("encoder",settings["encoder_base"]),revision=settings["base_revision"])
        else:
            self.baseline=joblib.load(models/"baseline.joblib")
        e5=configured("e5",RETRIEVER)
        self.embed_tokenizer=AutoTokenizer.from_pretrained(e5,**model_kwargs("e5"))
        self.embed_model=AutoModel.from_pretrained(e5,**model_kwargs("e5")).eval()
        self.index=self.encode(["passage: "+r["title"]+". "+r["text"] for r in self.rows])
        gen=configured("qwen",GENERATOR)
        self.qwen_tokenizer=AutoTokenizer.from_pretrained(gen,**model_kwargs("qwen"))
        self.qwen=AutoModelForCausalLM.from_pretrained(
            gen,torch_dtype=torch.float16 if self.device=="cuda" else torch.float32,
            use_safetensors=True,**model_kwargs("qwen")).to(self.device).eval()
        self.speech=None

    @torch.inference_mode()
    def encode(self, texts):
        inputs=self.embed_tokenizer(texts,padding=True,truncation=True,max_length=256,return_tensors="pt")
        hidden=self.embed_model(**inputs).last_hidden_state
        mask=inputs["attention_mask"].unsqueeze(-1)
        vectors=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
        return torch.nn.functional.normalize(vectors,p=2,dim=1).numpy()

    @torch.inference_mode()
    def predict(self, question):
        if self.classifier=="baseline":
            return str(self.baseline.predict([question])[0])
        tokens=self.intent_tokenizer(question,return_tensors="pt",max_length=96,truncation=True)
        return self.label_map[int(self.intent_model(**tokens).logits.argmax(-1)[0])]

    def retrieve(self, question, intent):
        vector=self.encode(["query: "+question])[0]
        similarities=self.index @ vector
        # A named June date paired with an application action expresses a deadline enquiry,
        # including when paperwork and appeals give the same question a different primary intent.
        dated_enquiry = bool(re.search(r"\b(?:[1-9]|[12]\d|30)(?:st|nd|rd|th)?\s+(?:of\s+)?june\b",question,re.I)
            and re.search(r"\b(?:apply|submit|submission|application)\b",question,re.I))
        ranked=[]
        for r,s in zip(self.rows,similarities):
            matched=bool(re.search(ALIASES[r["passage_id"]],question,re.I))
            if r["rule_id"] == "closing_date" and dated_enquiry:
                matched = True
            bonus=(0.02 if r["topic"]==intent else 0.0)+(0.11 if matched else 0.0)
            ranked.append({**r,"similarity":float(s),"boost":bonus,"score":float(s)+bonus})
        return sorted(ranked,key=lambda r:-r["score"])[:3]

    @torch.inference_mode()
    def draft(self, question, hits):
        sources="\n".join(f'{r["passage_id"]}: {r["text"]}' for r in hits)
        system=(
            "You are a source selector for a fictional student bursary. Return ONLY one JSON object "
            'with keys "ids" and "gaps", each a list. Include every passage ID that directly answers a requested fact, '
            "not merely a related subject. Never choose a closing date to answer an appeal or a fee to answer payout timing. "
            'Gaps may contain "appeal", "payment_date" or "other", only when raised but unsupported. '
            'Example response format: {"ids":["X-01"],"gaps":[]}. '
            'If no source answers the question use {"ids":[],"gaps":["other"]}.'
        )
        messages=[{"role":"system","content":system},
                  {"role":"user","content":f"Passages:\n{sources}\n\nQuestion (English or Nigerian Pidgin): {question}\nJSON only."}]
        tokens=self.qwen_tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(self.device)
        generated=self.qwen.generate(**tokens,max_new_tokens=70,do_sample=False,
                                     pad_token_id=self.qwen_tokenizer.eos_token_id)
        return self.qwen_tokenizer.decode(generated[0,tokens["input_ids"].shape[1]:],skip_special_tokens=True)

    def answer(self,question,language):
        q=(question or "").strip()
        if not 1<=len(q)<=800: raise ValueError("Enter a question of 1–800 characters.")
        start=time.perf_counter()
        intent=self.predict(q)
        hits=self.retrieve(q,intent)
        raw=self.draft(q,hits)
        # Reject policy facts that happen to be present in the evidence but
        # that the student did not ask about. Verified prose is not enough.
        curated_gaps=[key for key,patt in GAP_CUES.items() if re.search(patt,q,re.I)]
        cleaned=re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$","",raw,flags=re.I).strip()
        cues={sid for sid,patt in ALIASES.items() if re.search(patt,q,re.I)}
        if re.search(r"\b[1-9][0-9]?\s+june\b",q,re.I) and re.search(r"\b(?:apply|date|deadline|close)\b",q,re.I):
            cues.add("B-01")
        if "appeal" in curated_gaps and "B-01" in cues and not re.search(
                r"when.{0,35}(?:close|deadline)|(?:what|which|real|final).{0,18}(?:date|deadline)|\b(?:apply|submit) on\b|which day",
                q,re.I):
            cues.remove("B-01")
        money=bool(re.search(r"\b(?:fee|fees|cost|charge|free|amount|price|how much|budget|pay)\b",q,re.I))
        ids_to_block={"F-01","F-02"} if (not money or
            ("payment_date" in curated_gaps and not {"F-01","F-02"}.intersection(cues))) else set()
        if curated_gaps and not cues:
            ids_to_block=set(ROUTING)
        # Exact rule mentions are deterministic evidence for a component of a
        # multi-part question. Use them only if that policy passage was retrieved.
        retrieved={r["passage_id"] for r in hits}
        direct = set(cues) & retrieved - ids_to_block
        if "B-01" in direct and not re.search(r"deadline|close|last day|final (?:bursary |application )?date|last (?:bursary |application )?date|\bapply on\b|\bsubmit on\b|which day|closing date",q,re.I):
            direct.remove("B-01")
        if "F-02" in direct and not money:
            direct.remove("F-02")
        if curated_gaps and not direct:
            ids_to_block.update(ROUTING)
        try:
            decision=json.loads(cleaned)
            if isinstance(decision,dict) and isinstance(decision.get("ids"),list) and all(isinstance(x,str) for x in decision["ids"]):
                model_ids=[sid for sid in decision["ids"] if sid in retrieved and sid not in ids_to_block]
                chosen=([r["passage_id"] for r in hits if r["passage_id"] in direct]
                        if direct else model_ids)
                model_gaps = decision.get("gaps", [])
                general_gap = isinstance(model_gaps, list) and "other" in model_gaps
                reported = curated_gaps or (["other"] if general_gap or not chosen else [])
                cleaned=json.dumps({"ids":chosen,"gaps":reported})
        except ValueError:
            if curated_gaps or direct:
                chosen=[r["passage_id"] for r in hits if r["passage_id"] in direct]
                cleaned=json.dumps({"ids":chosen,"gaps":curated_gaps})
        answer,cited,valid=parse_decision(cleaned,hits,language)
        trace={"classifier":self.classifier,"predicted_intent":intent,"top_three":[r["passage_id"] for r in hits],
               "cited_ids":cited,"draft_passed_validation":valid,"seconds":round(time.perf_counter()-start,3)}
        return qualify_date(q,language,answer,cited),trace,hits,raw

    def transcribe(self,audio):
        if audio is None: return ""
        rate, raw=audio
        if rate<=0 or not len(raw): return ""
        samples=raw.astype(np.float32)
        if np.issubdtype(raw.dtype,np.signedinteger): samples/=abs(np.iinfo(raw.dtype).min)
        elif np.issubdtype(raw.dtype,np.unsignedinteger):
            midpoint=(np.iinfo(raw.dtype).max+1)/2; samples=(samples-midpoint)/midpoint
        if samples.ndim==2: samples=samples.mean(axis=1)
        if rate!=16000:
            f=gcd(rate,16000); samples=resample_poly(samples,16000//f,rate//f)
        if self.speech is None:
            self.speech=pipeline("automatic-speech-recognition",model=configured("whisper",SPEECH),
                                 device=0 if self.device=="cuda" else -1,**model_kwargs("whisper"))
        result=self.speech({"sampling_rate":16000,"raw":samples},generate_kwargs={"task":"transcribe","language":"en"})
        return result["text"].strip()

    def interface(self):
        return build_interface(self.predict,self.retrieve,self.draft,self.transcribe,NOTICE_DIR,answerer=self.answer)
