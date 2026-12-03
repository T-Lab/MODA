"""Step 2 (GPU): fine-tune all-mpnet-base-v2 on schema triplets and write the representations X.

    python representation/finetune.py                    # 60 cells, packaged descriptions
    python representation/finetune.py --db tpc_e --seed 42
    python representation/finetune.py --desc results/descriptions   # descriptions from step 1

Writes results/X/<db>/<seed>.npy (row-normalised, float64, rows in schema order) and
compares each with the packaged X. Triplet loss, Euclidean distance, margin 0.5, 3 epochs,
batch 16, lr 2e-5, 10% warm-up; seeds derived from "<db>:<seed>".
GPU kernels are not bitwise deterministic across hardware and library versions; the paper's
X was produced with torch 2.12.0+cu130, sentence-transformers 3.1.1 and transformers 4.45.2.
"""
import argparse
import gc
import os
import shutil
import tempfile
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

os.environ['WANDB_MODE'] = 'disabled'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from representation.common import DATA, DBS, ROOT, SEEDS, build_triplets, schema, seed_int, table_text

BASE_MODEL = 'sentence-transformers/all-mpnet-base-v2'
BASE_REVISION = 'e8c3b32edf5434bc2275fc9bab85f82640a19130'
MARGIN, EPOCHS, BATCH, LR = 0.5, 3, 16, 2e-5


def cell(db, seed, desc_root, out_root, device, base_model=None):
    import torch
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader
    s = schema(db)
    order = s['order']
    ddir = Path(desc_root) / db / seed if desc_root else DATA / db / 'descriptions' / seed
    texts = [table_text(s['tables'][t], (ddir / f'{t}.txt').read_text(encoding='utf-8')) for t in order]
    si = seed_int(db, seed)
    trips = build_triplets(order, s['foreign_keys'], random.Random(si))
    ix = {t: i for i, t in enumerate(order)}

    t0 = time.time()
    torch.manual_seed(si); np.random.seed(si); random.seed(si)
    model = (SentenceTransformer(base_model, device=device) if base_model else
             SentenceTransformer(BASE_MODEL, revision=BASE_REVISION, device=device))
    # The pre-training encoding pass must not move the training RNG state.
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if device.startswith('cuda') else None
    before = np.asarray(model.encode(texts, batch_size=32, show_progress_bar=False), float)
    before /= np.linalg.norm(before, axis=1, keepdims=True)
    torch.set_rng_state(rng_cpu)
    if rng_cuda is not None:
        torch.cuda.set_rng_state_all(rng_cuda)
    examples = [InputExample(texts=[texts[ix[t]] for t in row]) for row in trips]
    dl = DataLoader(examples, shuffle=True, batch_size=BATCH)
    loss = losses.TripletLoss(model, distance_metric=losses.TripletDistanceMetric.EUCLIDEAN, triplet_margin=MARGIN)
    work, cwd = tempfile.mkdtemp(), os.getcwd()
    os.chdir(work)  # the trainer writes temporary checkpoints/ into the working directory
    try:
        model.fit(train_objectives=[(dl, loss)], epochs=EPOCHS, warmup_steps=max(1, int(.1 * len(dl) * EPOCHS)),
                  optimizer_params={'lr': LR}, show_progress_bar=False)
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)
    e = np.asarray(model.encode(texts, batch_size=32, show_progress_bar=False), float)
    x = e / np.linalg.norm(e, axis=1, keepdims=True)
    out = Path(out_root) / db
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f'{seed}.npy', x)
    np.save(out / f'{seed}_before_finetune.npy', before)
    del model, loss
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    ref = np.load(DATA / db / 'X' / f'{seed}.npy')
    return dict(db=db, seed=seed, triplets=len(trips), seconds=time.time() - t0,
                identical=bool(np.array_equal(x, ref)), max_abs_diff=float(np.max(np.abs(x - ref))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--db', nargs='*', default=DBS, choices=DBS)
    p.add_argument('--seed', nargs='*', default=SEEDS, choices=SEEDS)
    p.add_argument('--desc', default=None, help='directory of <db>/<seed>/<table>.txt; default: packaged')
    p.add_argument('--out', default=str(ROOT / 'results' / 'X'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--base-model', default=None, help='local snapshot directory of all-mpnet-base-v2 (same revision)')
    a = p.parse_args()
    rows = []
    for db in a.db:
        for seed in a.seed:
            r = cell(db, seed, a.desc, a.out, a.device, a.base_model)
            rows.append(r)
            print(f"{db} seed {seed}: {r['triplets']} triplets, {r['seconds']:.0f}s, "
                  f"identical to packaged X: {r['identical']} (max |diff| {r['max_abs_diff']:.2e})", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / 'finetune_report.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
