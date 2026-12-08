"""Launch the shared Gradio application locally or on Hugging Face Spaces."""
import argparse
import os


def build_demo(classifier="auto"):
    on_zero = os.getenv("SPACES_ZERO_GPU", "").lower() in {"true", "1"}
    if on_zero:
        import spaces  # The ZeroGPU integration starts before PyTorch is imported.
    if os.getenv("SPACE_ID"):
        os.environ.setdefault("CAMPUS_DEVICE", "cpu")
    from runtime import CampusDesk
    desk = CampusDesk(classifier)

    if on_zero:
        from spaces.zero.errors import ZeroGPUTaskException

        cpu_draft = desk.draft

        @spaces.GPU(duration=30)
        def gpu_draft(question, hits):
            desk.device = "cuda"
            try:
                desk.qwen.to("cuda")
                return cpu_draft(question, hits)
            finally:
                desk.qwen.to("cpu")
                desk.device = "cpu"

        # Only an admitted question with retrieved evidence reaches this callback.
        def draft_with_fallback(question, hits):
            try:
                return gpu_draft(question, hits)
            except ZeroGPUTaskException as exc:
                if "No CUDA GPUs are available" not in str(exc.exception):
                    raise
                # The worker is a separate process. The original CPU model is still available.
                return cpu_draft(question, hits)

        desk.draft = draft_with_fallback

    return desk.interface()


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--classifier", choices=["auto", "baseline", "lora"], default="auto")
    args = parser.parse_args()
    build_demo(args.classifier).queue(default_concurrency_limit=1).launch(
        share=False, allowed_paths=[str(Path(__file__).resolve().parent / "data/notices")],
        server_name="0.0.0.0" if os.getenv("SPACE_ID") else None)


if __name__ == "__main__":
    main()
