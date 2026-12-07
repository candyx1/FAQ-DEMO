import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = Path(os.environ.get("FAQ_MODEL_DIR", ROOT / "models"))
RESULTS_DIR = ROOT / "results"
MODELS = {
    "bge-small-zh-v1.5": {
        "revision": "7999e1d",
        "sha256": "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
        "tokenizer_extra": "vocab.txt",
    },
    "bge-reranker-base": {
        "revision": "2cfc18c",
        "sha256": "ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd",
        "tokenizer_extra": "sentencepiece.bpe.model",
    },
}

TOP_K = 5
MAX_LENGTH = 128
LEARNING_RATE = 0.10
MAX_BIAS = 0.40
