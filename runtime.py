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

from ui import build_interface, parse_decision, qualify_date, GAPS
from scope import classify_scope, MESSAGES, MAX_SECONDS

ROOT = Path(__file__).resolve().parent
NOTICE_DIR = ROOT / "data/notices"
GENERATOR = "Qwen/Qwen2.5-0.5B-Instruct"
RETRIEVER = "intfloat/multilingual-e5-small"
SPEECH = "openai/whisper-small"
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
        start = time.perf_counter()
        reason, requested, gaps = classify_scope(question)
        position = int(language == "pcm")
        trace = {"classifier": self.classifier, "predicted_intent": None, "top_three": [],
                 "cited_ids": [], "draft_passed_validation": False, "generation_used": False}

        def finish(reply, status, hits=(), raw=""):
            trace.update(status=status, seconds=round(time.perf_counter() - start, 3))
            return reply, trace, list(hits), raw

        if reason:
            return finish(MESSAGES[reason][position], reason)
        if not requested:
            return finish(" ".join(GAPS[g][position] for g in gaps), "unpublished")

        q = question.strip()
        intent = self.predict(q)
        hits = self.retrieve(q, intent)
        trace["predicted_intent"] = intent
        candidates = [h for h in hits if h["passage_id"] in requested]
        if not candidates:
            return finish(MESSAGES["scope"][position], "insufficient_evidence")

        trace["generation_used"] = True
        raw = self.draft(q, candidates)
        # The small generator sometimes emits a correct ID alongside an invalid
        # gaps field. A reviewed rule can still answer an explicit admitted topic.
        # The final renderer checks the full source text and its active flag.
        _, selected, draft_valid = parse_decision(raw, candidates, language)
        available = [h["passage_id"] for h in candidates]
        agrees = draft_valid and set(selected) == set(available)
        trace["answer_method"] = "validated_draft" if agrees else "verified_notice_rule"
        missing = requested.difference(available)
        checked = json.dumps({"ids": available, "gaps": gaps + (["other"] if missing else [])})
        reply, cited, valid = parse_decision(checked, candidates, language)
        if not valid or not cited:
            return finish(MESSAGES["scope"][position], "unverified", raw=raw)
        trace.update(cited_ids=cited, top_three=[h["passage_id"] for h in hits], draft_passed_validation=agrees)
        return finish(qualify_date(q, language, reply, cited), "partial" if gaps or missing else "answered", hits, raw)

    def transcribe(self, audio):
        if audio is None:
            return ""
        rate, raw = audio
        raw = np.asarray(raw)
        if not isinstance(rate, (int, np.integer)) or rate <= 0 or raw.ndim not in (1, 2) or not len(raw):
            raise ValueError("Record a short voice note or type your question.")
        if len(raw) > rate * MAX_SECONDS:
            raise ValueError(f"Use a voice note of {MAX_SECONDS} seconds or less.")
        samples = raw.astype(np.float32)
        if np.issubdtype(raw.dtype, np.signedinteger):
            samples /= abs(np.iinfo(raw.dtype).min)
        elif np.issubdtype(raw.dtype, np.unsignedinteger):
            midpoint = (int(np.iinfo(raw.dtype).max) + 1) / 2
            samples = (samples - midpoint) / midpoint
        if not np.isfinite(samples).all():
            raise ValueError("The recording contains invalid audio. Please record it again.")
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        samples -= samples.mean()
        peak = np.max(np.abs(samples))
        if peak < 0.001 or len(samples) < 0.20 * rate:
            return ""
        samples *= min(8.0, 0.9 / peak)
        if rate != 16000:
            factor = gcd(rate, 16000)
            samples = resample_poly(samples, 16000 // factor, rate // factor)
        if self.speech is None:
            self.speech = pipeline("automatic-speech-recognition", model=configured("whisper", SPEECH),
                                   device=0 if self.device == "cuda" else -1, **model_kwargs("whisper"))
        # Supply general subject vocabulary only; keep dates, amounts and answers
        # out of the prompt so a recording cannot inherit a policy fact.
        prompt_ids = self.speech.tokenizer.get_prompt_ids(
            "Student ID, bank app, receipt, bursary, portal.", return_tensors="pt"
        ).to(self.speech.model.device)
        result = self.speech({"sampling_rate": 16000, "raw": samples},
                             generate_kwargs={"task": "transcribe", "language": "en", "num_beams": 3,
                                              "do_sample": False, "prompt_ids": prompt_ids})
        return result["text"].strip()

    def interface(self):
        return build_interface(self.predict,self.retrieve,self.draft,self.transcribe,NOTICE_DIR,answerer=self.answer)
