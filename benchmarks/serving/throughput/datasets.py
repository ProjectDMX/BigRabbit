"""Rebuild the throughput request files in the working directory.

Run with Python 3.12 and PyArrow. Keep sources.json beside this script.
Without arguments, build the two MATH train splits and four single-request sets.
Use --gpqa with an authorized GPQA Diamond CSV or the historical request JSONL
to also build formal.jsonl. The CSV path has not been checked against the original
file. The JSONL path preserves the original option order directly.
"""
import argparse
import csv
import io
import json
import random
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

PLAN = json.loads(Path(__file__).with_name("sources.json").read_text())
TRAIN = "train-00000-of-00001.parquet"
MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
GPQA_SUFFIX = ("\n\nAnswer with the letter of the correct option in the form 'ANSWER: X' "
               "on the last line, where X is one of A, B, C, D.")


def source(dataset, filename):
    url = f"https://huggingface.co/datasets/{PLAN['huggingface'][dataset]}/{filename}"
    with urlopen(url) as stream:
        return io.BytesIO(stream.read())


def user(text):
    return [{"role": "user", "content": text}]


def write(name, rows):
    with open(name + ".jsonl", "w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


def training():
    pool = []
    for subject in PLAN["subjects"]:
        data = source("math", f"{subject}/{TRAIN}")
        problems = pq.read_table(data, columns=["problem"])["problem"].to_pylist()
        for i, problem in enumerate(problems):
            if 220 <= len(problem) <= 1200:
                pool.append({"id": f"math/train/{subject}/{i}", "messages": user(problem)})
    random.Random(1222).shuffle(pool)
    # Freeze the original near-duplicate exclusions so this split needs no GPQA data.
    selected = [row for i, row in enumerate(pool) if i not in PLAN["train_skip"]]
    write("tune", selected[:512])
    write("warmup", selected[512:1024])


def single_requests():
    chats = {}
    wanted = set(PLAN["chat-1k"] + PLAN["chat-8k"])
    data = source("wildchat", "data/train-00000-of-00014.parquet")
    for batch in pq.ParquetFile(data).iter_batches(batch_size=512, columns=["conversation_hash", "conversation"]):
        for i, key in enumerate(batch.column("conversation_hash").to_pylist()):
            if key in wanted:
                turns = batch.column("conversation")[i].as_py()
                chats[key] = [{"role": t["role"], "content": t["content"]} for t in turns[:-1]]

    edges = dict(zip(PLAN["code-1k"], PLAN["code_edge_chars"]))
    wanted = set(PLAN["code-1k"] + PLAN["code-8k"])
    with zipfile.ZipFile(source("longbench", "data.zip")) as archive:
        for split in ("lcc", "lcc_e"):
            for row in map(json.loads, archive.open(f"data/{split}.jsonl")):
                key = split + ":" + row["_id"]
                if key in wanted:
                    text = row["context"]
                    if n := edges.get(key):
                        text = text[:n] + text[-n:]
                    chats[key] = user("Please complete the code given below. \n" + text + "Next line of code:\n")

    # The measured command overrides the historical 512-token metadata with 1,024.
    for name in ("code-1k", "code-8k", "chat-1k", "chat-8k"):
        write(name, ({"id": f"{name}-{i:02d}", "messages": chats[key], "max_tokens": 512}
                     for i, key in enumerate(PLAN[name])))


def gpqa(path):
    with path.open(encoding="utf-8-sig") as file:
        if path.suffix == ".jsonl":
            return {r["id"]: r["messages"] for r in map(json.loads, file) if r["id"].startswith("gpqa_diamond_")}
        result = {}
        order = dict(PLAN["formal_head"])
        for row in csv.DictReader(file):
            key = "gpqa_diamond_" + row["Record ID"]
            choices = sorted(row[k].strip() for k in
                             ("Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"))
            options = "\n".join(f"{k}) {choices[int(i)]}" for k, i in zip("ABCD", order[key]))
            result[key] = user(row["Question"].strip() + "\n\n" + options + GPQA_SUFFIX)
        return result


def formal(path):
    messages = gpqa(path)
    for name in ("hmmt_feb_2026", "apex_shortlist"):
        data = source(name, "data/" + TRAIN)
        for row in pq.read_table(data, columns=["problem_idx", "problem"]).to_pylist():
            messages[f"{name}_p{row['problem_idx']:02d}"] = user(row["problem"].strip() + MATH_SUFFIX)
    data = source("beyondaime", "data/test.parquet")
    for i, p in enumerate(pq.read_table(data, columns=["problem"])["problem"].to_pylist()):
        messages[f"beyondaime_{i:03d}"] = user(p.strip() + MATH_SUFFIX)
    rows = [{"id": key, "messages": messages[key]} for key, _ in PLAN["formal_head"]]
    data = source("math500", "test.jsonl")
    for i, row in enumerate(map(json.loads, data)):
        if i not in PLAN["math500_skip"]:
            rows.append({"id": "math500/" + row["unique_id"], "messages": user(row["problem"])})
    write("formal", rows[:800])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpqa", type=Path, help="GPQA Diamond CSV or request JSONL for formal.jsonl")
    args = parser.parse_args()
    training()
    single_requests()
    if args.gpqa:
        formal(args.gpqa)
