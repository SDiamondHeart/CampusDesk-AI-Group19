"""Read the public notice files, validate the manifest and resolve dated amendments."""
import re
from pathlib import Path
import pandas as pd
from pypdf import PdfReader

DATA = Path(__file__).resolve().parent / "data"
NOTICE_DIR = DATA / "notices"

def load_passages():
    manifest = pd.read_csv(DATA / "source_manifest.csv", dtype=str, keep_default_na=False)
    records = manifest.to_dict("records")
    by_id = {row["passage_id"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Passage IDs must be unique.")

    texts = {}
    for name in manifest["file_name"].unique():
        path = NOTICE_DIR / name
        if path.suffix == ".csv":
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
            texts[name] = dict(zip(frame["passage_id"], frame["policy"]))
        else:
            source = "\n".join(page.extract_text() for page in PdfReader(path).pages)
            parts = re.split(r"\[([A-Z]-\d{2})\]\s*", source)[1:]
            texts[name] = {pid: " ".join(body.split()) for pid, body in zip(parts[::2], parts[1::2])}

    replaced_ids = set()
    for row in records:
        previous_id = row["replaces_passage_id"]
        if previous_id:
            previous = by_id[previous_id]
            if previous["rule_id"] != row["rule_id"] or previous["published_on"] >= row["published_on"]:
                raise ValueError(f"Check the amendment for {row['passage_id']}.")
            replaced_ids.add(previous_id)
        row["text"] = texts[row["file_name"]][row["passage_id"]]
        if not row["text"]:
            raise ValueError(f"Empty source passage {row['passage_id']}.")

    for row in records:
        row["active"] = row["passage_id"] not in replaced_ids
    return records


