"""Install CampusDesk locally or in Colab using the SDK version declared for Spaces."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def sdk_version():
    header = (ROOT / "README.md").read_text(encoding="utf-8").split("---", 2)[1]
    match = re.search(r"^sdk_version:\s*([0-9]+\.[0-9]+\.[0-9]+)\s*$", header, re.M)
    if match is None:
        raise ValueError("Set sdk_version in the Space README before installing.")
    return match.group(1)


if __name__ == "__main__":
    if sys.version_info < (3, 11):
        sys.exit("CampusDesk requires Python 3.11 or newer. The Space uses Python 3.12.")
    expected = sdk_version()
    colab_packages = []
    try:
        version("google-colab")
    except PackageNotFoundError:
        pass
    else:
        # Resolve Colab's cloud filesystem alongside Datasets, and supply IPython's Jedi dependency.
        colab_packages = ["gcsfs", "jedi>=0.16"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt"),
                    f"gradio=={expected}", *colab_packages], check=True)
    installed = version("gradio")
    if installed != expected:
        sys.exit(f"Expected Gradio {expected}, found {installed}")
    print(f"CampusDesk uses Python {sys.version.split()[0]} and Gradio {installed}")
