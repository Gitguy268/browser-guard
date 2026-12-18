"""Train a Page Guard encoder on Modal (the standing rule: training goes to Modal).

modal volume put page-guard data/page_url.jsonl data/page_url.jsonl   (and page_dom.jsonl)
modal run page_guard/modal_train.py --task page_dom --model jhu-clsp/ettin-encoder-17m --max-length 512 --epochs 2
modal run page_guard/modal_train.py --task page_url --data page_url_nophi.jsonl --run page_url_nophi --model jhu-clsp/ettin-encoder-32m --max-length 128
modal volume get page-guard runs/page_dom/best runs/page_dom/best
"""
import modal

app = modal.App("page-guard")
vol = modal.Volume.from_name("page-guard", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.15.0", "transformers==5.27.0", "datasets==5.2.0", "accelerate==1.16.0", "numpy")
         .add_local_file("train.py", "/root/bg/train.py"))


@app.function(gpu="A10G", image=image, volumes={"/vol": vol}, timeout=8 * 3600, cpu=8, memory=32768)
def train(args: list[str], task: str, data: str, run: str):
    import subprocess
    subprocess.run(["python", "train.py", "--task", task, *args, "--data", f"/vol/data/{data}", "--device", "cuda", "--out", f"/vol/runs/{run}", "--resume",
                    "--num-proc", "8", "--workers", "4"], check=True, cwd="/root/bg")
    vol.commit()


@app.local_entrypoint()
def main(task: str, model: str, data: str = "", run: str = "", max_length: int = 512, epochs: float = 2, batch: int = 32,
         grad_accum: int = 1, lr: float = 5e-5, save_steps: int = 1000):
    train.remote(["--model", model, "--max-length", str(max_length), "--epochs", str(epochs), "--batch", str(batch),
                  "--grad-accum", str(grad_accum), "--lr", str(lr), "--save-steps", str(save_steps)],
                 task, data or f"{task}.jsonl", run or task)
