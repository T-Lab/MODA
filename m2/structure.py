"""Tree structure (intermediate views, height) and per-round W/OPT for module-two trees.

intermediate views = distinct group counts strictly between K and 1 visited by the tree;
height = maximum root-to-leaf depth; W/OPT on rounds with m <= 16 (exact bitmask DP over the
same catalog). Five schemas x seeds 1/6/42.
"""
import json, os, time
from functools import lru_cache
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent.parent
DBS = ['tpc_e', 'stack_exchange', 'adventure_works', 'musicbrainz', 'magento']
SEEDS = [int(s) for s in os.environ.get("MODA_M2_SEEDS", "1,6,42").split(",")]
TAGS = ['a2']


def exact(catalog, units):
    idx = {u: i for i, u in enumerate(units)}
    ch = [(sum(1 << idx[u] for u in c['units']), len(c['units']) - 1) for c in catalog]
    @lru_cache(None)
    def solve(rem):
        if not rem: return 0
        bit = rem & -rem
        best = solve(rem ^ bit)
        for mask, v in ch:
            if mask & bit and mask & rem == mask:
                best = max(best, v + solve(rem ^ mask))
        return best
    return solve((1 << len(units)) - 1)


def depth(tree):
    nodes = {n['id']: n for n in tree['nodes']}
    root = tree['active'][0]
    def d(u):
        return 0 if not nodes[u]['children'] else 1 + max(d(c) for c in nodes[u]['children'])
    return d(root)


res, packing = {}, []
for tag in TAGS:
    rows = []
    for db in DBS:
        for s in SEEDS:
            t = json.loads((HERE / 'outputs/m2_trees' / f'{db}_s{s}.json').read_text())
            assert t['status'] == 'complete' and len(t['active']) == 1
            K = t['base_count']
            counts = {r['m'] for r in t['rounds']} - {K}
            counts |= {len(t['active'])}
            inter = len([m for m in {r['m'] for r in t['rounds']} | {1} if 1 < m < K])
            multi = sum(any(len(x) > 2 for x in r['selected']) for r in t['rounds'])
            rows.append(dict(db=db, seed=s, K=K, rounds=len(t['rounds']), intermediate=inter, height=depth(t),
                             seconds=t['seconds'], multiway_rounds=multi,
                             selected=[r['selected'] for r in t['rounds']]))
            if tag == 'a2':
                for r in t['rounds']:
                    if r['m'] <= 16:
                        units = sorted({u for c in r['catalog'] for u in c['units']} | set(u for sel in r['selected'] for u in sel))
                        active_units = list(range(r['m']))  # placeholder size check only
                        opt = exact(r['catalog'], units)
                        packing.append(dict(db=db, seed=s, round=r['round'], m=r['m'], W=r['reward'], OPT=opt))
    per_db = {db: {k: mean(x[k] for x in rows if x['db'] == db) for k in ('intermediate', 'height', 'seconds')} for db in DBS}
    res[tag] = dict(mean={k: mean(x[k] for x in rows) for k in ('intermediate', 'height', 'seconds', 'multiway_rounds')},
                    per_db=per_db, rows=rows)
ratios = [p['W'] / p['OPT'] for p in packing]
out = dict(structure={k: dict(mean=v['mean'], per_db=v['per_db']) for k, v in res.items()},

           packing=dict(rounds=len(packing), mean_ratio=mean(ratios), exact_optimum=sum(abs(r - 1) < 1e-12 for r in ratios),
                        rows=packing),
           base_K_mean=mean(x['K'] for x in res['a2']['rows']))
(HERE / 'outputs/m2_eval/structure.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != 'packing'} | dict(packing={k: v for k, v in out['packing'].items() if k != 'rows'}), indent=1))
