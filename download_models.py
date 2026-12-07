import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import shutil
import subprocess

from faq.config import MODELS, MODEL_DIR


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def download(model, filename, source, curl):
    info = MODELS[model]
    destination = Path(MODEL_DIR) / model / filename
    expected_hash = info["sha256"] if filename == "model.safetensors" else None
    if destination.is_file() and destination.stat().st_size:
        if expected_hash is None or sha256(destination) == expected_hash:
            print(f"[ready] {model}/{filename}", flush=True)
            return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    if source == "modelscope":
        url = f"https://www.modelscope.cn/models/BAAI/{model}/resolve/master/{filename}"
    else:
        url = f"https://huggingface.co/BAAI/{model}/resolve/{info['revision']}/{filename}"
    subprocess.run(
        [curl, "--fail", "--location", "--silent", "--show-error", "--retry", "3",
         "--connect-timeout", "20", "--max-time", "600", "--output", str(temporary), url],
        check=True,
    )
    if expected_hash and sha256(temporary) != expected_hash:
        raise RuntimeError(f"SHA-256 mismatch: {model}/{filename}")
    temporary.replace(destination)
    print(f"[downloaded] {model}/{filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Download the two local BGE models.")
    parser.add_argument("--source", choices=("huggingface", "modelscope"), default="huggingface")
    args = parser.parse_args()
    curl = shutil.which("curl")
    if curl is None:
        parser.exit(1, "curl is required to download the files. See README.md.\n")
    common = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "model.safetensors")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(download, model, filename, args.source, curl)
            for model, info in MODELS.items()
            for filename in (*common, info["tokenizer_extra"])
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
