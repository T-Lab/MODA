"""Summarize module-one runs: mean ARI/AMI per schema and macro averages over the six schemas.

Run from the repository root after audit/run_moda.py:
  python -I audit/sum10.py [--seeds 1,6,9,10,11,13,14,15,42,2024]
Missing runs are reported and skipped.
"""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
DBS = ["tpc_e", "stack_exchange", "adventure_works", "musicbrainz", "magento", "gitlab"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="1,6,9,10,11,13,14,15,42,2024")
    a = p.parse_args()
    truth = json.loads((ROOT / "inputs" / "labels_reference_only_for_eval.json").read_text())
    macro = []
    for db in DBS:
        rows = []
        for s in a.seeds.split(","):
            f = ROOT / "outputs" / "m1" / f"{db}_s{s}.json"
            if not f.exists():
                print("missing", f.name); continue
            z = json.loads(f.read_text())["z"]
            rows.append((adjusted_rand_score(truth[db], z), adjusted_mutual_info_score(truth[db], z)))
        if rows:
            m = np.mean(rows, 0); macro.append(m)
            print(f"{db:16s} ARI {m[0]:.3f}  AMI {m[1]:.3f}  (runs {len(rows)})")
    if macro:
        m = np.mean(macro, 0)
        print(f"{'macro':16s} ARI {m[0]:.3f}  AMI {m[1]:.3f}  (schemas {len(macro)})")


if __name__ == "__main__":
    main()
