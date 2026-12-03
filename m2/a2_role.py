"""Cluster-to-Tree Organization (module two) with the model parameters fixed at the module-one output.

A node is a set of base clusters. J(state) = -(sum_C S(C; theta) + log prior(theta)), where S is the cluster
score of the module-one model and theta is read from m2/export_state.py, so the change of J for a merge depends
only on the merged nodes. Each round sets the adaptive threshold from all pair costs, grows compatible pairs into
multiway candidates, and selects disjoint candidates by greedy weighted set packing.
Usage: python -I m2/a2_role.py <db> <run>   (writes outputs/m2_trees/<db>_s<run>.json)
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '1'
import sys, json, math, time, itertools, hashlib, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'src')); sys.path.insert(0, str(HERE / 'audit'))
import numpy as np
import torch
from factorial_model import FactorialCtx
from center_model import CenterTheta
from cross_score import load, set_partition

EPS = 1e-8


def linear_quantile(values, alpha):
    values = sorted(values)
    pos = (len(values) - 1) * alpha
    low, high = int(math.floor(pos)), int(math.ceil(pos))
    return values[low] + (pos - low) * (values[high] - values[low])


def pack(candidates):
    key = lambda c: (-(len(c['units']) - 1), c['cost'], tuple(c['units']))
    chosen, occupied = [], set()
    for c in sorted(candidates, key=key):
        if not occupied.intersection(c['units']):
            chosen.append(c); occupied.update(c['units'])
    return chosen


class Scorer:
    def __init__(self, db, seed):
        st = json.loads((HERE / 'outputs' / 'm2_inputs' / f'{db}_s{seed}.json').read_text())
        assert st['z_identical_to_archive']
        P, edges, dim = load(db, seed)
        assert hashlib.sha256(np.ascontiguousarray(P).tobytes()).hexdigest() == st['P_sha256']
        m = FactorialCtx(P, edges, q=3, k0=5., variant='both', audit_trace=False, log=lambda s: None)
        t = st['theta']
        m.th = CenterTheta(np.asarray(t['U']), np.asarray(t['a']), np.asarray(t['u']), np.zeros(3),
                           np.zeros((3, 3)), float(t['alpha']), float(t['log_s2']))
        set_partition(m, st['z'])
        self.prior = float(m._prior(m.th))
        jf = float(m.J_full())
        assert abs(jf - st['J_full']) <= 1e-6 * max(1., abs(jf)), (jf, st['J_full'])
        self.m, self.state, self.calls = m, st, 0
        groups = {}
        for i, l in enumerate(st['z']):
            groups.setdefault(l, []).append(i)
        self.base = sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])  # base id = rank by min table index
        self.cache = {}

    def S(self, tables):
        key = tuple(sorted(tables))
        if key not in self.cache:
            self.calls += 1
            self.cache[key] = float(self.m._terms(key)[0])
        return self.cache[key]

    def J(self, node_tables):
        return -(sum(self.S(t) for t in node_tables) + self.prior)


def build(db, seed):
    sc = Scorer(db, seed)
    t0 = time.monotonic()
    nodes = {i: dict(id=i, base_clusters=[i], tables=b, children=[], round_created=0) for i, b in enumerate(sc.base)}
    active, rounds = list(nodes), []
    J0 = sc.J([nodes[u]['tables'] for u in active])
    assert abs(-J0 - sc.state['J_full']) <= 1e-6 * max(1., abs(J0))
    while len(active) > 1:
        rid, m, t_round = len(rounds) + 1, len(active), time.monotonic()
        act = tuple(sorted(active))
        tab = {u: nodes[u]['tables'] for u in act}

        def cand(units):
            units = tuple(sorted(units))
            union = sorted(i for u in units for i in tab[u])
            delta = -(sc.S(union) - sum(sc.S(tab[u]) for u in units))   # Delta J of merging these nodes
            return dict(units=units, dJ=delta, cost=delta / (len(units) - 1), tables=union)

        pairs = {p: cand(p) for p in itertools.combinations(act, 2)}
        alpha = min(1., 1. / math.sqrt(m))
        tau = linear_quantile([x['cost'] for x in pairs.values()], alpha)
        catalog = {x['units']: x for x in pairs.values() if x['cost'] <= tau + EPS}
        chains = []
        for anchor in act:
            order = sorted((u for u in act if u != anchor), key=lambda u: (pairs[tuple(sorted((anchor, u)))]['cost'], u))
            cur = pairs[tuple(sorted((anchor, order[0])))]
            ch = dict(anchor=anchor, accepted_sizes=[], stopped_at=None)
            if cur['cost'] > tau + EPS:
                ch['stopped_at'] = 2; chains.append(ch); continue
            units = [anchor, order[0]]; ch['accepted_sizes'].append(2)
            for added in order[1:]:
                new = cand(units + [added])
                ext = new['dJ'] - cur['dJ']
                if not (new['cost'] <= tau + EPS and ext <= tau + EPS):
                    ch['stopped_at'] = len(units) + 1; break
                catalog.setdefault(new['units'], new)
                units, cur = units + [added], new
                ch['accepted_sizes'].append(len(units))
            chains.append(ch)
        catalog = sorted(catalog.values(), key=lambda x: x['units'])
        selected = pack(catalog)
        if not selected:
            return finish(db, seed, sc, nodes, active, rounds, t0, 'no_admissible_candidates')
        occupied = {u for x in selected for u in x['units']}
        nxt = [u for u in act if u not in occupied]
        J_before = sc.J([tab[u] for u in act])
        for x in selected:
            nid = len(nodes)
            nodes[nid] = dict(id=nid, base_clusters=sorted(b for u in x['units'] for b in nodes[u]['base_clusters']),
                              tables=x['tables'], children=list(x['units']), round_created=rid, anchored_cost=x['cost'])
            nxt.append(nid)
        J_after = sc.J([nodes[u]['tables'] for u in nxt])
        assert abs((J_after - J_before) - sum(x['dJ'] for x in selected)) <= 1e-6 * max(1., abs(J_after))
        rounds.append(dict(round=rid, m=m, alpha=alpha, tau=tau, pairs=len(pairs), catalog_size=len(catalog),
                           selected=[list(x['units']) for x in selected], reward=sum(len(x['units']) - 1 for x in selected),
                           r=max(len(x['units']) for x in catalog), J_before=J_before, J_after=J_after,
                           catalog=[dict(units=list(x['units']), cost=x['cost']) for x in catalog],
                           chains=chains, seconds=time.monotonic() - t_round))
        active = sorted(nxt)
    return finish(db, seed, sc, nodes, active, rounds, t0, 'complete')


def finish(db, seed, sc, nodes, active, rounds, t0, status):
    return dict(db=db, seed=seed, status=status, seconds=time.monotonic() - t0,
                base_count=len(sc.base), base_tables=sc.base, active=active, rounds=rounds,
                nodes=[{k: v for k, v in n.items() if k != 'tables'} for n in nodes.values()],
                score_calls=sc.calls, theta_fixed=True, input=f'outputs/m2_inputs/{db}_s{seed}.json',
                input_sha256=hashlib.sha256((HERE / 'outputs' / 'm2_inputs' / f'{db}_s{seed}.json').read_bytes()).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('db'); ap.add_argument('seed', type=int)
    a = ap.parse_args()
    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    out = HERE / 'outputs' / 'm2_trees' / f'{a.db}_s{a.seed}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return
    res = build(a.db, a.seed)
    out.write_text(json.dumps(res))
    print(a.db, a.seed, res['status'], len(res['rounds']), 'rounds', round(res['seconds'], 2), 's', flush=True)


if __name__ == '__main__':
    main()
