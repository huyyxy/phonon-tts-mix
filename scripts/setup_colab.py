"""Build an isolated Python for the GPU jobs. Never replace the notebook kernel."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run(args, cwd=HERE, check=True)


def setup(venv, audio):
    os.environ.pop("PYTHONPATH", None)
    os.environ["UV_HTTP_TIMEOUT"] = "180"
    os.environ["UV_HTTP_RETRIES"] = "5"
    if audio and any(shutil.which(program) is None for program in ("sox", "ffmpeg")):
        run("apt-get", "-qq", "update")
        run("apt-get", "-qq", "install", "-y", "sox", "ffmpeg", "libsndfile1")
    if not shutil.which("uv"):
        run(sys.executable, "-m", "pip", "install", "--quiet", "uv")
    python = venv / "bin/python"
    if not python.exists():
        run("uv", "venv", "--python", "3.12", venv)
    packages = "requirements-colab.txt" if audio else "requirements.txt"
    run("uv", "pip", "install", "--python", python, "-r", packages)
    run("uv", "pip", "check", "--python", python)
    run(python, "-c", """
import torch, moshi, sentencepiece, soundfile
print("torch", torch.__version__, "Moshi", moshi.__version__, "SPM", sentencepiece.__version__)
assert torch.cuda.is_available(), '请在 Colab 更改运行时类型，选用 GPU。'
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
""")
    if audio:
        run(python, "-c", """
from qwen_tts import Qwen3TTSModel
from funasr import AutoModel
from funasr.models.sense_voice.model import SenseVoiceSmall
import whisper
print("Qwen3-TTS, SenseVoice and Whisper imports OK")
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=Path("/content/mini-phonon-venv"))
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args()
    setup(args.venv, not args.core_only)
