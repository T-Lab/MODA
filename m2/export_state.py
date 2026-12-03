"""Module-two input export: rerun module one and save the partition together with the fitted parameters.

Model, settings and schedule are identical to audit/run_moda.py (q=3, k0=5, refit every 50).
Additionally saves the final shared parameters theta = (U, a, u, alpha, log_s2), J and J_full, and
checks that z equals the result of audit/run_moda.py for the same input (refuses to write otherwise).
Usage: python -I m2/export_state.py <db> <seed>
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '1'
import sys, json, time, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'src')); sys.path.insert(0, str(HERE / 'audit'))
import numpy as np
import torch
from factorial_model import FactorialCtx
from cross_score import load


def main():
    db, seed = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    dest = HERE / 'outputs' / 'm2_inputs'; dest.mkdir(parents=True, exist_ok=True)
    out = dest / f'{db}_s{seed}.json'
    if out.exists(): return
    archived_path = HERE / 'outputs' / 'm1' / f'{db}_s{seed}.json'
    archived = json.loads(archived_path.read_text())
    P, edges, dim = load(db, seed)
    t0 = time.monotonic()
    m = FactorialCtx(P, edges, q=3, k0=5., variant='both', audit_trace=False, log=lambda s: None)
    m.upd = 50
    r = m.run()
    elapsed = time.monotonic() - t0
    z = list(r['z'])
    same = z == list(archived['z'])
    th = m.th
    row = dict(db=db, seed=seed, q=3, k0=5., upd=50, dim=dim,
               z=z, K=r['K'], J=float(r['J']), J_full=float(m.J_full()), elapsed=elapsed,
               z_identical_to_archive=same, archive_path=str(archived_path),
               archive_sha256=hashlib.sha256(archived_path.read_bytes()).hexdigest(),
               P_sha256=hashlib.sha256(np.ascontiguousarray(P).tobytes()).hexdigest(),
               theta=dict(U=th.U.tolist(), a=th.a.tolist(), u=th.u.tolist(), alpha=float(th.alpha),
                          log_s2=float(th.log_s2)))
    if not same:
        (dest / f'{db}_s{seed}.MISMATCH.json').write_text(json.dumps(row))
        raise SystemExit('partition differs from archive')
    out.write_text(json.dumps(row))
    print(db, seed, 'ok', r['K'], round(elapsed, 1), flush=True)


if __name__ == '__main__':
    main()
