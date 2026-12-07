import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

from opencc import OpenCC

from faq.config import DATA_DIR, ROOT

SOURCE = "https://huggingface.co/datasets/dltdojo/ecommerce-faq-chatbot-dataset"
ROWS_URL = ("https://datasets-server.huggingface.co/rows?"
            "dataset=dltdojo%2Fecommerce-faq-chatbot-dataset&config=default&split=train&offset=0&length=100")
OUTPUT = ROOT / "runtime" / "public-faq"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Convert the public FAQ to simplified Chinese.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--selection", type=Path, default=DATA_DIR / "public_faq_eval.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "source-response.json"
    if not raw_path.is_file():
        curl = shutil.which("curl")
        if curl is None:
            parser.error("curl is required to download the public FAQ.")
        partial = raw_path.with_suffix(".part")
        subprocess.run([curl, "-fLsS", "--retry", "2", "--max-time", "60", "-o", str(partial), ROWS_URL], check=True)
        partial.replace(raw_path)

    raw = json.loads(raw_path.read_bytes())
    rows = {item["row_idx"]: item["row"] for item in raw["rows"]}
    selection = json.loads(args.selection.read_text(encoding="utf-8"))["catalog"]
    indices = [entry["row"] for entry in selection]
    if len(indices) != 30 or len(set(indices)) != 30:
        raise ValueError("Expected 30 distinct source rows for the comparison catalog.")
    missing = set(indices) - rows.keys()
    if missing:
        raise ValueError(f"Selected rows missing from the source: {sorted(missing)}")
    converter = OpenCC("tw2sp")
    catalog = []
    for entry in selection:
        index = entry["row"]
        row = rows[index]
        catalog.append({
            "id": f"pub-{index:03d}",
            "question": entry["question"] if "question" in entry else converter.convert(row["q_hant"].strip()),
            "answer": entry["answer"] if "answer" in entry else converter.convert(row["a_hant"].strip()),
            "category": entry["category"],
        })
    catalog_path = args.output / "faq.json"
    write_json(catalog_path, catalog)
    write_json(args.output / "provenance.json", {
        "source": SOURCE, "converter": "OpenCC tw2sp",
        "source_sha256": sha256(raw_path.read_bytes()).hexdigest(),
        "faq_sha256": sha256(catalog_path.read_bytes()).hexdigest(),
        "selected_indices": indices,
        "question_repairs": sum("question" in entry for entry in selection),
        "answer_repairs": sum("answer" in entry for entry in selection),
    })
    print(f"Prepared {len(catalog)} FAQ entries in {catalog_path}.")


if __name__ == "__main__":
    main()
