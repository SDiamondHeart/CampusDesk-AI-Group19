# CampusDesk model artefacts

- `baseline.joblib`: the trained character TF–IDF and logistic regression baseline. Load this pickle only from a trusted copy of the package.
- `intent_encoder/`: PEFT adapter, saved classification head and tokenizer. The adapter is loaded on the exact public base revision in `training_settings.json`.
- `label_map.json`, `training_settings.json`: class mapping and reproduction settings.
- `deployment_choice.json`: approved choice for this experiment.
- `runtime_revisions.json`: source revisions for retrieval, generation and speech.

The Colab demo and local app use these artefacts as shipped. The training notebook can reproduce the experiment separately.
