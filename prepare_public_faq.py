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
    if set(rows) != set(range(79)) or raw["num_rows_total"] != 79:
        raise ValueError("Expected all 79 rows in the published split.")
    converter = OpenCC("tw2sp")
    all_rows = {
        index: {"id": f"pub-{index:03d}", "question": converter.convert(row["q_hant"].strip()),
                "answer": converter.convert(row["a_hant"].strip())}
        for index, row in sorted(rows.items())
    }
    write_json(args.output / "all79_simplified.json", list(all_rows.values()))

    selection = json.loads(args.selection.read_text(encoding="utf-8"))["catalog"]
    if len(selection) != 30 or len({entry["row"] for entry in selection}) != len(selection):
        raise ValueError("Expected 30 distinct source rows for the comparison catalog.")
    catalog = []
    for entry in selection:
        row = all_rows[entry["row"]]
        catalog.append({**row, "category": entry["category"],
                        **{field: entry[field] for field in ("question", "answer") if field in entry}})
    catalog_path = args.output / "faq.json"
    write_json(catalog_path, catalog)
    selected_by_id = {row["id"]: row for row in catalog}
    expanded_path = args.output / "faq79.json"
    write_json(expanded_path, [selected_by_id.get(row["id"], {**row, "category": "未分类"})
                               for row in all_rows.values()])
    write_json(args.output / "provenance.json", {
        "source": SOURCE, "source_rows": len(rows), "converter": "OpenCC tw2sp",
        "source_sha256": sha256(raw_path.read_bytes()).hexdigest(),
        "faq_sha256": sha256(catalog_path.read_bytes()).hexdigest(),
        "faq79_sha256": sha256(expanded_path.read_bytes()).hexdigest(),
        "selected_indices": [entry["row"] for entry in selection],
        "question_repairs": sum("question" in entry for entry in selection),
        "answer_repairs": sum("answer" in entry for entry in selection),
    })
    print(f"Converted {len(rows)} rows. Selected {len(catalog)} FAQ entries in {catalog_path}.")


if __name__ == "__main__":
    main()
