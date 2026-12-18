# source env.sh: keep every cache and temp file on SDrive (the Mac disk is nearly full)
D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token" HF_HOME="$D/.cache/hf" UV_CACHE_DIR="$D/.cache/uv" PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
export PATH="$HOME/.venvs/browser-guard/bin:$PATH"  # venv off SDrive: exFAT breaks venv symlinks
# TMPDIR stays on the Mac: exFAT has no unix sockets, which torch_shm_manager needs
