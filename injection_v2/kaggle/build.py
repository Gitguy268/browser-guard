"""Bundle train.py into one private Kaggle script kernel, then push it:
  python injection_v2/kaggle/build.py && kaggle kernels push -p injection_v2/kaggle/job --accelerator NvidiaTeslaT4
  kaggle kernels output lucasvandeweerd/injection-guard-v2 -p runs/injection_v2"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
job = HERE / "job"
job.mkdir(exist_ok=True)
head = '''import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.0"], check=True)
sys.argv = ["train.py", "--out", "/kaggle/working"]
'''
(job / "run.py").write_text(head + (HERE.parent / "train.py").read_text())
(job / "kernel-metadata.json").write_text(json.dumps(dict(
    id="lucasvandeweerd/injection-guard-v2", title="injection guard v2", code_file="run.py", language="python", kernel_type="script",
    is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[]), indent=2))
