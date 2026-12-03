"""Run Table-to-Cluster Formation (module one) on one schema and run.

q: role dimension (default 3). Environment: K0 (kappa0, default 5), OUT_DIR (output folder, default outputs/m1).
Usage: python -I audit/run_moda.py <db> <run> [q]
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '1'
import sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'src')); sys.path.insert(0, str(HERE / 'audit'))
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from factorial_model import FactorialCtx
from cross_score import load


def main():
    db, seed = sys.argv[1], int(sys.argv[2]); q = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    tag = '' if q == 3 else f'_q{q}'
    k0 = float(os.environ.get('K0', '5'))
    if k0 != 5.: tag += f'_k0{k0:g}'
    dest = Path(os.environ['OUT_DIR']) if os.environ.get('OUT_DIR') else HERE / 'outputs' / 'm1'; dest.mkdir(parents=True, exist_ok=True)
    out = dest / f'{db}_s{seed}{tag}.json'
    if out.exists(): return
    P, edges, dim = load(db, seed)
    t0 = time.monotonic()
    m = FactorialCtx(P, edges, q=q, k0=k0, variant='both', audit_trace=False, log=lambda s: print(s, flush=True))
    m.upd = 50
    r = m.run()
    truth = json.loads((HERE / 'inputs' / 'labels_reference_only_for_eval.json').read_text())[db]
    row = dict(db=db, seed=seed, k0=k0, q=q, z=list(r['z']), K=r['K'], J=float(r['J']), elapsed=time.monotonic() - t0,
               ARI=float(adjusted_rand_score(truth, r['z'])), AMI=float(adjusted_mutual_info_score(truth, r['z'])),
               a=np.asarray(m.th.a).tolist(), u=np.asarray(m.th.u).tolist(), alpha=float(m.th.alpha),
               stats=r.get('stats'), rounds=r.get('rounds'), first_nonzero_a_K=next((p['K'] for p in r['parameter_phase_records'] if any(x > 1e-6 for x in p['rule_after']['a'])), None))
    out.write_text(json.dumps(row))


if __name__ == '__main__':
    main()
