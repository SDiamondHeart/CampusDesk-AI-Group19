---
title: CampusDesk AI
emoji: 🎓
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: Bursary helpdesk in English and Nigerian Pidgin
---

# CampusDesk AI
**Gen AI Group 19 · Generative AI with Hugging Face · Capstone project**

A student heard that applications close on 14 June. Another notice moved the deadline to 10 June. Which date should they trust, and do they still need a fee receipt? CampusDesk AI answers questions like this for **Gen AI Group 19 Bursary**, a fictional institution. Students choose English or Nigerian Pidgin, type or dictate a question, and open the exact PDF section or CSV row supporting each answer.

[Open the central notebook in Colab](https://colab.research.google.com/github/SDiamondHeart/CampusDesk-AI-Group19/blob/main/CampusDesk_Group19.ipynb) · [Try the public Space](https://huggingface.co/spaces/SDH16/CampusDesk-AI-Group19) · [Browse the GitHub repository](https://github.com/SDiamondHeart/CampusDesk-AI-Group19)

## Start here

In Colab, connect a runtime and run the notebook from the top. A T4 is helpful. The default path loads the shipped classifiers, checks their predictions, calls the retrieval and generation models, transcribes a sample, and opens Gradio. By default the notebook retrains the LoRA adapter in a fresh run directory. In the Space, choose your reply language and ask **“I fit still apply on 12 June? Which paper I need carry?”** Open B-01 for the changed date and A-02 for the attachments. Ask about a late appeal to see how the system handles missing policy.

Ask one question of up to 144 characters. Voice notes allow one speaker and up to 30 seconds. Read and correct the transcript before asking. CampusDesk answers public student policy questions and declines personal records, institutional finances and unpublished tuition amounts. Short or unfamiliar wording may need rephrasing. The new voice model has only been evaluated on synthetic course fixtures; errors in accents, dates and amounts are possible.

The Space uses Python 3.12. Spaces reads the Gradio version from `sdk_version` in this README. Colab and local installs read the same setting through `install_app.py`. Shared model and data dependencies live in `requirements.txt`. Use a fresh Python 3.12 environment and run these commands from the project root.

```sh
python install_app.py
python app.py
```

The Colab link above opens the notebook on GitHub’s main branch. Changes to the app, notebook or dependencies trigger the Space publishing workflow. Automatic publication uses the repository’s `HF_TOKEN` or `HFToken` Actions secret with write access to the Space. Section 9 of the notebook can publish the same release from Colab.

Open the local address printed by Gradio. First launch needs internet access to download the pinned public model bases. In Colab the temporary Gradio URL is shareable while the runtime is active. The permanent public demo is the Space linked above. To use speech, record or upload up to 30 seconds, press **Transcribe**, correct the text, choose the reply language, and press **Ask CampusDesk**. Typing directly uses the same answer path. If a ZeroGPU worker cannot initialise CUDA, the Space completes the answer with the same model on CPU.

## How the answer is built

```mermaid
flowchart TD
  V[Voice note] --> W[Whisper] --> Q[Editable question]
  T[Typed question] --> Q
  Q --> C[Intent classifier]
  Q --> R[E5 retrieval]
  C --> R
  P[Active PDF and CSV passages] --> R
  R --> G[Qwen reads top three passages]
  G --> A[Checked claims and next steps]
  L[Reply language] --> A
  A --> S[Open cited notice and section]
```

The deployed classifier uses character TF–IDF and logistic regression. It gives a small ranking boost to one of four topics. E5 still searches every active passage, so a fees prediction can return a required document. A dated replacement retires only the earlier closing-date passage. Qwen receives the retrieved passages that match an admitted policy topic. A refusal before generation consumes no generator tokens. A renderer checks IDs and the wording of the original passage before producing the English or Pidgin answer, checklist and source list. The model can still miss a relevant claim. The trace shows the predicted intent, retrieved IDs, cited IDs and latency.

| Component | Model or method | Where to inspect it |
|---|---|---|
| Intent baseline | Character 2–5 gram TF–IDF, logistic regression | `models/baseline.joblib` |
| Fine-tuned intent classifier | `Davlan/afro-xlmr-mini` with rank-8 LoRA and a four-label head | `models/intent_encoder/`, `compare_saved.py` |
| Passage retrieval | `intfloat/multilingual-e5-small` | `runtime.py`, `corpus.py` |
| Grounded generation | `Qwen/Qwen2.5-0.5B-Instruct` | `runtime.py`, `ui.py` |
| Transcription | `openai/whisper-small` | `runtime.py` |

## Reproduce the evidence

```sh
python verify.py
python compare_saved.py --out classifier_reload.json
python assess.py --out runs/assessment-01
python train_evaluate.py --out runs/training-01
python app.py --classifier lora
```

The baseline and encoder share 80 training, 20 validation and 20 held-out requests. Family IDs keep translations and close paraphrases together. The eight source files, passage permissions and replacement links are in `data/`. To rebuild the index, restart the app. It reads the actual PDFs and CSV and embeds the active passages. To recreate missing authored notices, run `python build_notices.py`. When changing policy text, update its approved bilingual rendering in `ui.py`.

The [7 December guardrail evaluation](evaluation/release-47870834549-1/) recorded 20/20 supported answers, 8/8 missing-information checks and 12/12 bilingual pairs. The four synthetic voice clips still contain transcription errors. Three changed transcripts await human review.

The earlier experiment is preserved in `evaluation/reference/`, including actual model drafts, scores and four synthetic voice traces. The prior institution name occurs in those historic records. The revised gold file uses the Group 19 name. The [6 December regression run](evaluation/release-47593282363-1/) repeats the full assessment after improving deadline retrieval for multi-part questions. It recorded 20/20 supported answers, 8/8 missing-information cases, 12/12 bilingual pairs and 1/4 raw synthetic voice clips preserving key details. The [5 December Group 19 release run](evaluation/release-47490026475-1/) records the classifier reload, typed outputs and four voice traces. See the [technical findings (PDF)](reports/Technical_Findings.pdf) or [plain-text version](reports/Technical_Findings.txt) and the [scoring notes](evaluation/SCORING.md) for denominators, limits and provenance.

## Privacy and reuse

The notice collection and labelled examples are fictional. Group 19 permits public sharing and reuse of these authored materials with attribution. Model weights retain their upstream licences. The app processes voice and text in its Python runtime. The public Space sends inputs to the hosting server. Gradio periodically clears temporary files and the app keeps no question log. The evaluation scripts save only the supplied fictional test fixtures and their outputs. The four recordings use synthetic speech and provide no measure of real Nigerian accents.

## Class and model references

- Ibrahim, Bashirudeen Opeyemi. *RAG with LangChain and Chroma*, Week 7, Day 2. The project follows the course sequence of retrieval, evidence, generation and inspection. Its nine active passages fit in an exact in-memory index.
- Oladipupo, Flora. *Translation and Multilingual Generative AI*, Week 9. The paired tests preserve dates, quantities and negation across languages.
- *Generative AI with Hugging Face*, Week 6 notebook and Week 10, Day 1, *Risks and Responsible Use*. The capstone brief sets the split, evidence and evaluation requirements.
- [AfroXLMR-mini](https://huggingface.co/Davlan/afro-xlmr-mini) · [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora) · [Multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) · [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Whisper Small](https://huggingface.co/openai/whisper-small) · [Gradio Spaces](https://huggingface.co/docs/hub/spaces-sdks-gradio)