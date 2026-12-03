"""Build inputs/ (the layout read by module one and module two) from data/.

  data/<db>/X/<seed>.npy                  -> inputs/Xft_s<seed>/X_<db>.npy   (fine-tuned)
  data/<db>/schema.json -> inputs/inputs.json (order, edges) and inputs/labels_reference_only_for_eval.json

Usage: python -I representation/export_inputs.py [--x DIR]   (DIR holds <db>/<seed>.npy, e.g. results/X from finetune.py)
Reference labels are written to a separate file and are read only by evaluation code.
"""
import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DBS = ["tpc_e", "stack_exchange", "adventure_works", "musicbrainz", "magento", "gitlab"]
SEEDS = [1, 6, 9, 10, 11, 13, 14, 15, 42, 2024]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--x", default=None); a = p.parse_args()
    out = ROOT / "inputs"; out.mkdir(exist_ok=True)
    inputs, labels = {}, {}
    for db in DBS:
        s = json.loads((ROOT / "data" / db / "schema.json").read_text())
        inputs[db] = dict(order=s["order"], edges=s["edges"])
        labels[db] = [s["reference"][t] for t in s["order"]]
        for seed in SEEDS:
            f = (Path(a.x) / db / f"{seed}.npy") if a.x else ROOT / "data" / db / "X" / f"{seed}.npy"
            d = out / f"Xft_s{seed}"; d.mkdir(exist_ok=True)
            shutil.copyfile(f, d / f"X_{db}.npy")
    (out / "inputs.json").write_text(json.dumps(inputs))
    (out / "labels_reference_only_for_eval.json").write_text(json.dumps(labels))
    print("wrote", out)


if __name__ == "__main__":
    main()
