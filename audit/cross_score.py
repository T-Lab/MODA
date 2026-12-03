"""Input loading and partition utilities shared by module one and module two.

load(): reads a representation matrix and the foreign-key pairs, centers the matrix and projects it onto its
leading principal components (dimension set by the participation ratio of the eigenvalues).
set_partition(): loads a fixed partition into a model instance.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '1'
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'src'))
import numpy as np
import torch


def load(db, seed):
    X = np.load(HERE / 'inputs' / f'Xft_s{seed}' / f'X_{db}.npy')
    data = json.loads((HERE / 'inputs' / 'inputs.json').read_text())[db]; c = X - X.mean(0)
    ev = np.linalg.eigvalsh(c.T @ c); ev = ev[ev > 0]; dim = int(round(float(ev.sum()**2 / (ev**2).sum())))
    _, sv, vt = np.linalg.svd(c, full_matrices=False)
    return c @ vt[:dim].T, [tuple(e) for e in data['edges']], dim


def set_partition(m, labels):
    groups = {}
    for i, l in enumerate(labels): groups.setdefault(l, []).append(i)
    m.members = {m.n + k: sorted(g) for k, g in enumerate(groups.values())}
    m.z = [None] * m.n
    for k, g in m.members.items():
        for i in g: m.z[i] = k
    m.next = m.n + len(m.members)
    m._recache()

