# CampusDesk AI intent adapter

AfroXLMR-mini with a rank-8 PEFT LoRA adapter and a saved four-class classification head.
The exact base model revision, hyperparameters, label map and test predictions are in the parent project.
This adapter is the experimental comparison model. The shipped Gradio app uses the better-scoring
TF–IDF baseline by default. Select `python app.py --classifier lora` to inspect the adapter separately.
