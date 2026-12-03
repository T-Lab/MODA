"""Shared small-pilot search protocol and bookkeeping audit.

Use ``class AuditCtx(SearchAuditMixin, CtxRole): pass`` (and the same mixin
for every model variant). This deliberately differs from upstream lazy search:
merge candidates are the *union* of both directed candidate lists, and all are
rescored after every accepted merge/parameter update. It is exact best-improving
within that declared neighborhood, not an all-partition or all-pairs optimum.
Single-table moves retain the upstream source-cluster neighborhood.

No starting partition is accepted: run() requires the constructor's singletons.
Both baseline and variant must use this protocol; compare metrics against each
other, not against old lazy-search numbers as a clean model-only ablation.
"""
import math
import time


class SearchAuditError(RuntimeError):
    pass


class SearchAuditMixin:
    improvement_tol = 1e-9

    def __init__(self, *args, audit_trace=True, **kwargs):
        self.audit_trace_enabled = bool(audit_trace)
        self.audit_trace = []
        self.audit_summary = dict(partition_steps=0, theta_calls=0,
                                  max_cached_full_error=0., min_partition_delta=None,
                                  min_theta_delta=None)
        self._audit_started = time.monotonic()
        super().__init__(*args, **kwargs)

    def merge_candidates(self):
        """Canonical union, including pairs proposed only by the larger ID."""
        return sorted({tuple(sorted((k, l)))
                       for k in self.members
                       for l in self._cand(k)
                       if l in self.members and l != k})

    def _audit_state(self):
        cached, full = float(self.J()), float(self.J_full())
        if not math.isfinite(cached) or not math.isfinite(full):
            raise SearchAuditError('Nonfinite full/cached objective')
        error = abs(cached - full)
        self.audit_summary['max_cached_full_error'] = max(
            self.audit_summary['max_cached_full_error'], error)
        if error > 1e-7 + 1e-10 * max(abs(cached), abs(full)):
            raise SearchAuditError(f'Cached/full objective mismatch: {error:g}')
        members = [i for m in self.members.values() for i in m]
        if sorted(members) != list(range(self.n)):
            raise SearchAuditError('Members are not a partition of the tables')
        if any(self.z[i] != k for k, m in self.members.items() for i in m):
            raise SearchAuditError('Membership IDs and z disagree')
        return full

    def _record(self, kind, before, after, **extra):
        delta = after - before
        if delta < -(1e-7 + 1e-10 * max(abs(before), abs(after))):
            raise SearchAuditError(f'{kind} decreased full objective by {-delta:g}')
        key = 'min_partition_delta' if kind == 'partition' else 'min_theta_delta'
        old = self.audit_summary[key]
        self.audit_summary[key] = delta if old is None else min(old, delta)
        if self.audit_trace_enabled:
            record = dict(kind=kind, before=before, after=after, delta=delta,
                          K=len(self.members), elapsed=time.monotonic() - self._audit_started,
                          **extra)
            if kind == 'partition':
                record['z'] = list(self.z)
            self.audit_trace.append(record)

    def _apply(self, payload):
        before = self._audit_state()
        result = super()._apply(payload)
        after = self._audit_state()
        self.audit_summary['partition_steps'] += 1
        self._record('partition', before, after,
                     removed_ids=list(payload[1]), new_ids=list(result))
        return result

    def theta_phase(self, *args, **kwargs):
        before = self._audit_state()
        changed = super().theta_phase(*args, **kwargs)
        after = self._audit_state()
        self.audit_summary['theta_calls'] += 1
        self._record('theta', before, after, reported_changed=bool(changed))
        return changed

    def merge_phase(self):
        count = 0
        while True:
            best_gain, best_payload = self.improvement_tol, None
            # Stable lexical order also fixes ties without reference labels.
            for k, l in self.merge_candidates():
                gain, payload = self._delta(
                    [self.members[k] + self.members[l]], [k, l])
                if not math.isfinite(gain):
                    raise SearchAuditError('Nonfinite merge gain')
                if gain > best_gain:
                    best_gain, best_payload = gain, payload
            if best_payload is None:
                return count
            self._apply(best_payload)
            count += 1
            self._after_accept()

    def _move_candidates(self, i):
        k = self.z[i]
        rest = [x for x in self.members[k] if x != i]
        for l in sorted(self._cand(k)):
            if l == k or l not in self.members:
                continue
            groups = ([rest] if rest else []) + [self.members[l] + [i]]
            yield ('move', i, k, l), groups, [k, l]
        if rest:
            yield ('split_singleton', i, k, None), [rest, [i]], [k]

    def move_phase(self, max_pass=10):
        total = 0
        for _ in range(max_pass):
            moved = 0
            for i in range(self.n):
                best_gain, best_payload = self.improvement_tol, None
                for _, groups, removed in self._move_candidates(i):
                    gain, payload = self._delta(groups, removed)
                    if not math.isfinite(gain):
                        raise SearchAuditError('Nonfinite move gain')
                    if gain > best_gain:
                        best_gain, best_payload = gain, payload
                if best_payload is not None:
                    self._apply(best_payload)
                    moved += 1
                    self._after_accept()
            total += moved
            if not moved:
                break
        return total

    def audit_stop(self):
        """Recheck every declared merge/move/singleton-split at final theta."""
        maximum = {'merge': None, 'move': None, 'split_singleton': None}
        counts = {key: 0 for key in maximum}
        witness = {key: None for key in maximum}

        def consider(kind, gain, operation):
            if not math.isfinite(gain):
                raise SearchAuditError('Nonfinite final candidate gain')
            counts[kind] += 1
            if maximum[kind] is None or gain > maximum[kind]:
                maximum[kind] = float(gain)
                witness[kind] = operation

        for k, l in self.merge_candidates():
            gain, _ = self._delta([self.members[k] + self.members[l]], [k, l])
            consider('merge', gain, [k, l])
        for i in range(self.n):
            for operation, groups, removed in self._move_candidates(i):
                gain, _ = self._delta(groups, removed)
                consider(operation[0], gain, list(operation))
        self._audit_state()
        improving = {k: v for k, v in maximum.items()
                     if v is not None and v > self.improvement_tol}
        result = dict(candidate_counts=counts, max_gain=maximum,
                      max_gain_witness=witness, passed=not improving,
                      scope='declared union merge and source-cluster move/singleton-split neighborhood at fixed final theta')
        if improving:
            raise SearchAuditError(f'Final neighborhood still improves: {result}')
        return result

    def run(self):
        if self.z != list(range(self.n)) or self.members != {i: [i] for i in range(self.n)}:
            raise SearchAuditError('This protocol requires the original singleton start')
        initial = self._audit_state()
        result = super().run()
        result['search_protocol'] = 'canonical_union_exact_merge_v1'
        result['initial_J'] = initial
        result['final_neighborhood_audit'] = self.audit_stop()
        result['audit_summary'] = dict(self.audit_summary)
        if self.audit_trace_enabled:
            result['trace'] = self.audit_trace
        return result


def test_asymmetric_candidate_union():
    """Regression: the upstream k<l filter drops (1,4) in this example."""
    class Tiny:
        members = {0: [0], 1: [1], 4: [2]}

        def _cand(self, k):
            return {0: {1}, 1: {0}, 4: {1}}[k]

    actual = SearchAuditMixin.merge_candidates(Tiny())
    assert actual == [(0, 1), (1, 4)], actual
    upstream = sorted((k, l) for k in Tiny.members for l in Tiny()._cand(k) if k < l)
    assert upstream == [(0, 1)]
    return dict(passed=True, corrected_pairs=actual, upstream_pairs=upstream)


if __name__ == '__main__':
    import json
    print(json.dumps(test_asymmetric_candidate_union()))
