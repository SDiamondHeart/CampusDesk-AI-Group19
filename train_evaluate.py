"""Reproduce the paired intent experiment in a fresh output directory."""
import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TOPICS = ["deadline", "eligibility", "documents", "fees"]
SEED = 42

def train_and_compare(out):
    MODELS = out / "models"
    EVALUATION = out / "evaluation"
    out.mkdir(parents=True, exist_ok=False)
    MODELS.mkdir()
    EVALUATION.mkdir()
    questions = pd.read_csv(DATA / "labelled_requests.csv")
    assert questions.groupby("family_id").split.nunique().max() == 1
    train = questions[questions.split.eq("train")]
    validation = questions[questions.split.eq("validation")]
    label_to_id = dict(zip(TOPICS, range(len(TOPICS))))
    id_to_label = dict(enumerate(TOPICS))
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline


    def macro_f1(expected, predicted):
        return f1_score(expected, predicted, labels=TOPICS, average="macro", zero_division=0)


    baseline_trials = []
    for regularisation in (0.5, 2.0):
        candidate = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True),
            LogisticRegression(C=regularisation, random_state=SEED, max_iter=1000),
        )
        candidate.fit(train["question"], train["topic"])
        value = macro_f1(validation["topic"], candidate.predict(validation["question"]))
        baseline_trials.append((value, regularisation, candidate))

    baseline_validation_f1, selected_c, baseline = max(baseline_trials, key=lambda trial: trial[0])
    joblib.dump(baseline, MODELS / "baseline.joblib")
    print("Validation trials (macro-F1, C):", [(score, c) for score, c, _ in baseline_trials])
    print("Selected baseline C:", selected_c)
    import torch
    from importlib.metadata import version
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
        Trainer, TrainingArguments, set_seed,
    )

    ENCODER_ID = "Davlan/afro-xlmr-mini"
    ENCODER_REVISION = "bc04038b969667884bd83cdd37bed9559c2c3d9c"
    if not ENCODER_REVISION:
        raise RuntimeError("Could not resolve the base encoder revision.")
    set_seed(SEED)
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
    else:
        print("No GPU attached. CPU training is possible but can be substantially slower.")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_ID, revision=ENCODER_REVISION)
    encoder = AutoModelForSequenceClassification.from_pretrained(
        ENCODER_ID, revision=ENCODER_REVISION, num_labels=len(TOPICS),
        id2label=id_to_label, label2id=label_to_id, use_safetensors=True,
    )


    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
                      lora_dropout=0.05, target_modules=["query", "value"],
                      modules_to_save=["classifier"], revision=ENCODER_REVISION)
    encoder = get_peft_model(encoder, lora)
    encoder.print_trainable_parameters()


    def encode_questions(frame):
        dataset = Dataset.from_dict({
            "question": frame["question"].tolist(),
            "labels": frame["topic"].map(label_to_id).tolist(),
        })
        return dataset.map(
            lambda rows: tokenizer(rows["question"], truncation=True, max_length=96),
            batched=True, remove_columns=["question"],
        )


    def encoder_metrics(prediction):
        logits, label_ids = prediction
        true_topics = [id_to_label[int(i)] for i in label_ids]
        predicted_topics = [id_to_label[int(i)] for i in logits.argmax(axis=1)]
        return {"macro_f1": macro_f1(true_topics, predicted_topics)}


    learning_rate = 2e-4
    epochs = 4
    batch_size = 8
    args = TrainingArguments(
        output_dir=str(MODELS / "training_checkpoints"),
        learning_rate=learning_rate, num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True, save_total_limit=2,
        weight_decay=0.01, seed=SEED, data_seed=SEED, report_to="none",
        label_names=["labels"],
    )
    print("Training device:", args.device)
    trainer = Trainer(
        model=encoder, args=args, train_dataset=encode_questions(train),
        eval_dataset=encode_questions(validation), processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=encoder_metrics,
    )
    trainer.train()
    checkpoint = MODELS / "intent_encoder"
    trainer.save_model(str(checkpoint))
    tokenizer.save_pretrained(checkpoint)
    (MODELS / "label_map.json").write_text(json.dumps(label_to_id, indent=2))
    (MODELS / "training_settings.json").write_text(json.dumps({
        "encoder_base": ENCODER_ID, "lora_rank": 8, "lora_alpha": 16,
        "lora_targets": ["query", "value"], "lora_dropout": 0.05, "base_revision": ENCODER_REVISION, "seed": SEED,
        "learning_rate": learning_rate, "max_epochs": epochs, "batch_size": batch_size,
        "max_input_tokens": 96, "weight_decay": 0.01,
        "best_checkpoint": Path(trainer.state.best_model_checkpoint).name,
        "encoder_validation_macro_f1": trainer.state.best_metric,
        "baseline_c": selected_c, "baseline_validation_macro_f1": baseline_validation_f1,
        "libraries": {name: version(name) for name in ("torch", "transformers", "datasets", "scikit-learn", "peft")},
    }, indent=2))
    print("Saved the trained encoder at", checkpoint)
    # Free trainer/optimizer memory before loading the answer and voice models.
    import gc
    del trainer, encoder, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from sklearn.metrics import confusion_matrix

    from peft import PeftModel

    test = pd.read_csv(DATA / "labelled_requests.csv", dtype=str, keep_default_na=False)
    test = test[test["split"].eq("test")].copy()
    loaded_baseline = joblib.load(MODELS / "baseline.joblib")
    def reload_encoder():
        adapter_path = MODELS / "intent_encoder"
        settings = json.loads((MODELS / "training_settings.json").read_text())
        base = AutoModelForSequenceClassification.from_pretrained(
            settings["encoder_base"], revision=settings["base_revision"], num_labels=len(TOPICS),
            id2label=id_to_label, label2id=label_to_id, use_safetensors=True,
        )
        tok = AutoTokenizer.from_pretrained(adapter_path)
        device = "cpu"
        model = PeftModel.from_pretrained(base, adapter_path).to(device).eval()

        def predict_batch(values):
            inputs = tok(values, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            with torch.inference_mode():
                labels = model(**inputs).logits.argmax(dim=1).tolist()
            return [id_to_label[i] for i in labels]
        return predict_batch


    predict_encoder = reload_encoder()
    test["baseline_prediction"] = loaded_baseline.predict(test["question"])
    test["encoder_prediction"] = predict_encoder(test["question"].tolist())
    results = {name: float(macro_f1(test["topic"], test[column])) for name, column in (
        ("baseline", "baseline_prediction"), ("encoder", "encoder_prediction"),
    )}
    matrix = pd.DataFrame(confusion_matrix(test["topic"], test["encoder_prediction"], labels=TOPICS),
                          index=pd.Index(TOPICS, name="Actual"), columns=pd.Index(TOPICS, name="Predicted"))
    test.to_csv(EVALUATION / "classifier_test_predictions.csv", index=False)
    matrix.to_csv(EVALUATION / "encoder_confusion_matrix.csv")
    results["test_count_per_topic"] = test["topic"].value_counts().to_dict()
    results["base_revision"] = json.loads((MODELS / "training_settings.json").read_text())["base_revision"]
    (EVALUATION / "classifier_metrics.json").write_text(json.dumps(results, indent=2))
    print(results)
    print(matrix.to_string())
    test.loc[test["topic"].ne(test["encoder_prediction"]), ["question", "language", "topic", "encoder_prediction"]]
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    train_and_compare(parser.parse_args().out)
