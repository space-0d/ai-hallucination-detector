import os
from pathlib import Path

SEED = 0
N = 2000
N_SAMPLES = 5
MAX_NEW_TOKENS = 24

GEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "facebook/bart-large-mnli"

# Fixed prompt. Never edit after generation starts, or the cache becomes inconsistent.
PROMPT = "Answer with a short phrase only.\nQuestion: {question}\nAnswer:"

ROOT = Path(__file__).resolve().parents[1]
# Override with env vars, e.g. on Colab: HALLU_DATA_DIR=/content/drive/MyDrive/hallu-detector/data
DATA_DIR = Path(os.environ.get("HALLU_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("HALLU_RESULTS_DIR", ROOT / "results"))
CACHE = DATA_DIR / "cache.jsonl"
LABEL_CSV = RESULTS_DIR / "label_check.csv"
RETRIEVAL_CACHE = DATA_DIR / "retrieval_cache.jsonl"
NLI_CACHE = DATA_DIR / "nli_cache.jsonl"

# On Colab, point this at a Drive folder so the cache survives disconnects:
#   DATA_DIR = Path("/content/drive/MyDrive/hallu-detector/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
