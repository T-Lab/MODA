"""Shared helpers: paths, schema loading, encoder input text and triplet construction."""
import collections
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
DBS = ["tpc_e", "stack_exchange", "adventure_works", "magento", "musicbrainz", "gitlab"]
SEEDS = ['1', '6', '9', '10', '11', '13', '14', '15', '42', '2024']
NAMES = {'tpc_e': 'TPC-E', 'stack_exchange': 'Stack Exchange', 'adventure_works': 'AdventureWorks',
         'magento': 'Magento', 'musicbrainz': 'MusicBrainz', 'gitlab': 'GitLab'}


def single_thread():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'


def read(p):
    return json.loads(Path(p).read_text())


def save(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(v, indent=1)); t.replace(p)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schema(db):
    return read(DATA / db / 'schema.json')


def seed_int(db, seed):
    return int(hashlib.sha256(f'{db}:{seed}'.encode()).hexdigest()[:8], 16)


def table_text(table, description):
    """Encoder input: table name, columns and the generated description."""
    return ('Table: ' + table['raw_name'] + '\nColumns: ' + ', '.join(table['columns'])
            + '\nDescription:\n' + description)


def build_triplets(order, fk_pairs, rng):
    """Schema-derived training triplets (anchor, positive, random negative).

    Positives: a table with exactly one outgoing foreign key and its target when the target
    has fewer than 20 referencing tables; tables referenced by exactly the same set of tables.
    """
    out_n = {t: set() for t in order}
    in_n = {t: set() for t in order}
    for src, dst in fk_pairs:
        out_n[src].add(dst)
        in_n[dst].add(src)
    pos = set()
    for t in order:
        if len(out_n[t]) == 1:
            j = next(iter(out_n[t]))
            if len(in_n[j]) < 20:
                pos.add((t, j))
    groups = collections.defaultdict(list)
    for t in order:
        if in_n[t]:
            groups[tuple(sorted(in_n[t]))].append(t)
    for g in groups.values():
        if len(g) > 1:
            for i, a in enumerate(g):
                for b in g[i + 1:]:
                    pos.add((a, b))
    trips = []
    for a, b in sorted(pos):
        for anchor, p in ((a, b), (b, a)):
            cands = [x for x in order if x != anchor and x != p]
            if not cands:
                continue
            trips.append((anchor, p, cands[rng.randrange(len(cands))]))
    return trips
