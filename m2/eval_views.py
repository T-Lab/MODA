"""Functional-view evaluation of the MODA trees.

Views: every intermediate frontier of the tree (1 < m < K group counts).
Metrics vs the flat reference: ARI, AMI (sklearn defaults); directed modularity Q (Leicht-Newman,
gamma=1, unique non-self FK pairs). Aggregation: views within input, seeds within schema, schemas.
  python -I m2/eval_views.py
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys, json, hashlib
from pathlib import Path
from statistics import mean
import numpy as np
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

HERE = Path(__file__).resolve().parent.parent
DBS = ['tpc_e', 'stack_exchange', 'adventure_works', 'musicbrainz', 'magento']
SEEDS = [int(s) for s in os.environ.get("MODA_M2_SEEDS", "1,6,42").split(",")]


def directed_modularity(labels, pairs):
    pairs = sorted({(int(i), int(j)) for i, j in pairs if i != j})
    E = len(pairs)
    if E == 0:
        return None
    n = len(labels)
    kout, kin = np.zeros(n), np.zeros(n)
    for i, j in pairs:
        kout[i] += 1; kin[j] += 1
    within = sum(1 for i, j in pairs if labels[i] == labels[j])
    lab = np.asarray(labels)
    expected = sum(kout[lab == g].sum() * kin[lab == g].sum() for g in set(labels)) / E
    return (within - expected) / E


def labels_from_base_groups(base_tables, base_group, n):
    lab = [None] * n
    for b, t in enumerate(base_tables):
        for i in t:
            lab[i] = base_group[b]
    return lab


def canon(labels):
    seen = {}
    return tuple(seen.setdefault(l, len(seen)) for l in labels)


def scores(labels, ref, pairs):
    return dict(ari=float(adjusted_rand_score(ref, labels)), ami=float(adjusted_mutual_info_score(ref, labels)),
                directed_modularity=float(directed_modularity(labels, pairs)))


def aggregate(rows):
    """rows[(db, seed, method)] = list of per-view score dicts -> per_seed, per_database, macro."""
    methods = sorted({k[2] for k in rows})
    keys = ['ari', 'ami', 'directed_modularity']
    per_seed = {db: {str(s): {me: {k: mean(v[k] for v in rows[(db, s, me)]) for k in keys} for me in methods}
                     for s in SEEDS} for db in DBS}
    per_db = {db: {me: {k: mean(per_seed[db][str(s)][me][k] for s in SEEDS) for k in keys} for me in methods} for db in DBS}
    macro = {me: {k: mean(per_db[db][me][k] for db in DBS) for k in keys} for me in methods}
    return per_seed, per_db, macro


def tree_views(tree):
    """group_count -> base id -> group label, for every frontier the tree passes through."""
    nodes = {n['id']: n for n in tree['nodes']}
    K = tree['base_count']
    active = list(range(K))
    out = {K: {b: b for b in range(K)}}
    for r in tree['rounds']:
        merged = {u for sel in r['selected'] for u in sel}
        new = [n['id'] for n in tree['nodes'] if n['round_created'] == r['round']]
        active = sorted([u for u in active if u not in merged] + new)
        lab = {}
        for g, u in enumerate(active):
            for b in nodes[u]['base_clusters']:
                lab[b] = g
        out[len(active)] = lab
    return out


def run():
    truth = json.loads((HERE / 'inputs' / 'labels_reference_only_for_eval.json').read_text())
    inputs = json.loads((HERE / 'inputs' / 'inputs.json').read_text())
    rows, views_out = {}, []
    for db in DBS:
        for s in SEEDS:
            moda = json.loads((HERE / 'outputs' / 'm2_trees' / f'{db}_s{s}.json').read_text())
            base = moda['base_tables']; K = len(base); n = sum(map(len, base))
            ref = truth[db]
            refi = {}
            ref_lab = [refi.setdefault(x, len(refi)) for x in ref]
            pairs = inputs[db]['edges']
            mv = tree_views(moda)
            counts = sorted((m for m in mv if 1 < m < K), reverse=True)
            for m in counts:
                for me, bg in (('moda', mv[m]),):
                    lab = labels_from_base_groups(base, [bg[b] for b in range(K)], n)
                    sc = scores(lab, ref_lab, pairs)
                    rows.setdefault((db, s, me), []).append(sc)
                    views_out.append(dict(database=db, seed=s, method=me, group_count=m, base_count=K,
                                          base_cluster_groups=[bg[b] for b in range(K)], predicted_labels=lab, **sc))
            if not counts:
                raise SystemExit(f'{db} s{s}: no intermediate view')
    per_seed, per_db, macro = aggregate(rows)
    res = dict(databases=DBS, seeds=SEEDS, aggregation='equal views within input, equal seeds, equal schemas',
               views=len([v for v in views_out if v['method'] == 'moda']), per_seed=per_seed, per_database=per_db, macro=macro)
    dest = HERE / 'outputs' / 'm2_eval'; dest.mkdir(parents=True, exist_ok=True)
    (dest / 'views.json').write_text(json.dumps(views_out))
    (dest / 'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(views=res['views'], per_database=per_db, macro=macro), indent=1))


if __name__ == '__main__':
    run()
