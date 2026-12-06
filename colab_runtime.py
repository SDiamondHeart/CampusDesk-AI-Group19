"""Run notebook model cells in an isolated project kernel, preserving Colab's own packages."""
import atexit
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv


def setup(root, use_gpu=False):
    from IPython import get_ipython
    from IPython.display import clear_output, display
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    root = Path(root).resolve()
    base = Path(tempfile.gettempdir()) / f"campusdesk-{sys.version_info.major}.{sys.version_info.minor}-{'gpu' if use_gpu else 'cpu'}"
    python = base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=False).create(base)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(VIRTUAL_ENV=str(base), PATH=str(python.parent) + os.pathsep + env["PATH"],
               PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false",
               CAMPUSDESK_COLAB=str(int("google.colab" in sys.modules)))
    pip = [sys.executable, "-m", "pip", "--python", str(python)]
    index = "cu126" if use_gpu else "cpu"
    if use_gpu and not shutil.which("nvidia-smi"):
        raise RuntimeError("Select a GPU in Runtime > Change runtime type, or use use_gpu=False.")
    subprocess.run([*pip, "install", "--quiet", "torch==2.7.1", "--index-url",
                    f"https://download.pytorch.org/whl/{index}"], check=True, env=env)
    subprocess.run([*pip, "install", "--quiet", "-r", str(root / "requirements.txt"),
                    "ipykernel>=6.29,<8"], check=True, env=env)
    subprocess.run([*pip, "check"], check=True, env=env)

    specs = base / "kernels"
    spec = specs / "campusdesk"
    spec.mkdir(parents=True, exist_ok=True)
    (spec / "kernel.json").write_text(json.dumps({
        "argv":[str(python), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name":"CampusDesk", "language":"python"}))
    manager = KernelManager(kernel_name="campusdesk", kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(specs)]))
    manager.start_kernel(cwd=str(root), env=env)
    client = manager.blocking_client()
    client.start_channels()
    client.wait_for_ready(timeout=90)

    def stop():
        client.stop_channels()
        manager.shutdown_kernel(now=True)

    atexit.register(stop)

    def show(message):
        kind, content = message["msg_type"], message["content"]
        if kind == "stream":
            stream = sys.stderr if content["name"] == "stderr" else sys.stdout
            print(content["text"], end="", file=stream, flush=True)
        elif kind in ("display_data", "execute_result", "update_display_data"):
            display(content["data"], raw=True, metadata=content.get("metadata", {}))
        elif kind == "clear_output":
            clear_output(wait=content.get("wait", False))
        elif kind == "error":
            print("\n".join(content.get("traceback", [])), file=sys.stderr)

    def campus(line, cell):
        try:
            reply = client.execute_interactive(cell, timeout=None, allow_stdin=False, output_hook=show)
        except KeyboardInterrupt:
            manager.interrupt_kernel()
            raise
        if reply["content"]["status"] != "ok":
            raise RuntimeError(reply["content"].get("ename","Project cell failed") + ": " +
                               reply["content"].get("evalue","See the project traceback above."))

    shell = get_ipython()
    if shell is None:
        stop()
        atexit.unregister(stop)
        raise RuntimeError("Run setup inside a Jupyter or Colab notebook.")
    old_cleanup = getattr(shell, "_campusdesk_cleanup", None)
    if old_cleanup:
        atexit.unregister(old_cleanup)
        old_cleanup()
    shell._campusdesk_cleanup = stop
    shell.register_magic_function(campus, magic_kind="cell", magic_name="campus")
    campus("", "from pathlib import Path\nimport os, sys, json, torch\nfrom IPython.display import display\n"
           "from importlib.metadata import version\nROOT = Path.cwd()\n"
           "print('Project Python:', sys.version.split()[0], '| Torch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())\n"
           "print({p:version(p) for p in ['transformers','peft','datasets','accelerate','scikit-learn','gradio']})")
    return python
