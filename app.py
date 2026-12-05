"""Launch the shared Gradio application locally or on Hugging Face Spaces."""
import os
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classifier", choices=["auto","baseline","lora"], default="auto")
    args = parser.parse_args()
    zero = os.getenv("SPACES_ZERO_GPU","").lower() in {"true","1"}
    if zero:
        import spaces
    from runtime import CampusDesk, NOTICE_DIR
    app = CampusDesk(args.classifier)
    if zero:
        app.answer = spaces.GPU(duration=30)(app.answer)
        # Small ASR model runs locally on CPU; no GPU reservation for transcription.
        app.speech = __import__("transformers").pipeline("automatic-speech-recognition",
            model="openai/whisper-tiny",revision="169d4a4341b33bc18d8881c4b69c2e104e1cc0af",device=-1)
    app.interface().queue(default_concurrency_limit=1).launch(
        share=False, allowed_paths=[str(NOTICE_DIR)], server_name="0.0.0.0" if os.getenv("SPACE_ID") else None)
if __name__=="__main__":
    main()
