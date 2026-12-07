"""Launch the shared Gradio application locally or on Hugging Face Spaces."""
import os
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classifier", choices=["auto","baseline","lora"], default="auto")
    args = parser.parse_args()
    # Free Spaces can serve the entire app on CPU. Colab keeps its selected device.
    if os.getenv("SPACE_ID"):
        os.environ.setdefault("CAMPUS_DEVICE", "cpu")
    from runtime import CampusDesk, NOTICE_DIR
    app = CampusDesk(args.classifier)
    app.interface().queue(default_concurrency_limit=1).launch(
        share=False, allowed_paths=[str(NOTICE_DIR)], server_name="0.0.0.0" if os.getenv("SPACE_ID") else None)
if __name__=="__main__":
    main()
