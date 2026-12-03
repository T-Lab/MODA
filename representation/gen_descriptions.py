#!/usr/bin/env python3
"""Step 1 (optional, GPU): generate table descriptions with Qwen3-8B served by vLLM.

Start an OpenAI-compatible server first, e.g. (vLLM 0.24.0):
    vllm serve Qwen/Qwen3-8B --served-model-name Qwen3-8B --port 8010 --max-model-len 32768
then
    python representation/gen_descriptions.py               # 6 schemas x 10 seeds
    python representation/gen_descriptions.py --db tpc_e --seed 42

Writes results/descriptions/<db>/<seed>/<table>.txt. Prompt, model and sampling settings are
those used for the paper (temperature 0.3, top-p 0.95, at most 300 new tokens, thinking
disabled, per-request seed). Sampling on a GPU server is not bitwise reproducible, so newly
generated descriptions are close to, not identical with, the packaged ones.
"""
import argparse, json, os, sys, time, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from representation.common import DATA, DBS, ROOT, SEEDS

BASE = os.environ.get("LLM_BASE_URL", "http://localhost:8010/v1")
MODEL = os.environ.get("LLM_MODEL_ID", "Qwen3-8B")
MAX_NEW = 300
GEN = dict(max_tokens=MAX_NEW, temperature=0.3, top_p=0.95)
WORKERS = 8

SYSTEM = (
    "You document relational database tables from their declared schema only. "
    "You never invent data."
)

USER = """You are given one table's declared schema: its name, its column names, their declared types, its primary key, and its declared foreign keys,. You are NOT given any data rows.

Write exactly three labelled sections, in this order:

RECORD: what one row of this table may represent - an entity, an event, or an association between other tables. If the column names do not make this clear, say that it is unclear.
FIELDS: what the main columns appear to carry, grouped by what they are for. Summarise from the column names and types only.
DECLARED RELATIONSHIPS: state each declared foreign key as a fact - which column references which table. If none are declared, say that none are declared.

Rules:
- Use only the schema and context given. Never write example rows, example values, counts, or a "Sample Data" section.
- Separate declared facts from inference. Mark every inference with "likely" or "appears to".
- A foreign key declares that a reference exists. Do not claim it means the two tables belong to the same subsystem, module or group.
- Do not propose a module name, a grouping, a cluster, or which other tables belong with this one.
- Do not invent a business purpose the names do not support. If the purpose is unclear, write that it is unclear.
- At most 150 words in total.

Table: ${table_name}
Columns: ${schema}
Column types: ${col_stats}
Primary key: ${pk}
Declared foreign keys: ${fk}
"""

def build(f):
    fk = (f.get("fk_description") or "").strip()
    return USER.replace("${table_name}", f["table_name"])                .replace("${db_context}", f.get("db_context") or "not provided")                .replace("${schema}", f["schema"])                .replace("${col_stats}", f.get("col_stats") or "not provided")                .replace("${pk}", f.get("pk") or "not declared")                .replace("${fk}", fk if fk else "none declared")

def one(client, name, f, outdir, deadline, seed):
    out_p = os.path.join(outdir, name + ".txt")
    if os.path.exists(out_p):
        return name, "skip"
    if time.time() > deadline:
        return name, "deadline"
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": build(f)}]
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=msgs, seed=seed,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                **GEN)
            pred = (r.choices[0].message.content or "").strip()
            open(out_p, "w", encoding="utf-8").write(pred)
            ntok = r.usage.completion_tokens if r.usage else -1
            trunc = " TRUNCATED" if ntok >= MAX_NEW else ""
            return name, f"{len(pred)}c {ntok}tok{trunc}"
        except Exception as e:
            if attempt == 2:
                return name, f"FAILED {e}"
            time.sleep(5)
    return name, "?"

def main(src, outdir, deadline, seed):
    client = OpenAI(base_url=BASE, api_key=os.environ.get("LLM_API_KEY", "EMPTY"))
    data = json.load(open(src))
    os.makedirs(outdir, exist_ok=True)
    json.dump({"protocol": "D2v4: D2 + column dtypes only",
               "model": MODEL, "endpoint": BASE, "thinking": "disabled",
               "seed": seed, "system": SYSTEM, "user_template": USER,
               "generation": GEN, "n": len(data), "source": str(src),
               "prompt_sha": hashlib.sha256((SYSTEM + USER).encode()).hexdigest()[:16]},
              open(os.path.join(outdir, "_gen_config.json"), "w"), indent=1)
    t0 = time.time(); done = 0
    items = sorted(data.items())
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(one, client, n, f, outdir, deadline, seed)
                for n, f in items]
        for i, fu in enumerate(futs, 1):
            name, st = fu.result()
            done += st != "FAILED" and not st.startswith("FAILED")
            if i % 10 == 0 or "FAILED" in st:
                print(f"[{i}/{len(items)}] {name} {st}  {time.time()-t0:.0f}s",
                      flush=True)
    print(f"done {done}/{len(items)} in {time.time()-t0:.0f}s", flush=True)
    return done

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", nargs="*", default=DBS, choices=DBS)
    p.add_argument("--seed", nargs="*", default=SEEDS, choices=SEEDS)
    p.add_argument("--out", default=str(ROOT / "results" / "descriptions"))
    p.add_argument("--hours", type=float, default=24.0, help="stop issuing new requests after this time")
    a = p.parse_args()
    deadline = time.time() + 3600 * a.hours
    for seed in a.seed:
        for db in a.db:
            print(f"=== {db} seed {seed} ===", flush=True)
            main(DATA / db / "prompts.json", os.path.join(a.out, db, seed), deadline, int(seed))
