# source this before running the scripts here (bash). Uses the environment you have active;
# if this folder sits inside the generation_loss checkout, that repo's .venv and model cache are used instead.
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -d "$P/.venv/lib/python3.11/site-packages" ]; then export PYTHONPATH="$P/.venv/lib/python3.11/site-packages"; fi
if [ -d "$P/.hf_cache/hub" ]; then export HF_HUB_CACHE="$P/.hf_cache/hub"; fi
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=8
unset P
