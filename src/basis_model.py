"""Learn one shared orthonormal role frame with unchanged center-model scores.

U has the uniform frame prior on Stiefel(d,q), relative to manifold volume.
Retraction coordinates are numerical proposals, not random variables. There is
no coordinate prior/Jacobian. Local q always starts from the content posterior.
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch

from center_model import CenterTheta, _CenterCtx
from center_core import solve_module, evaluate_module
from search_audit import SearchAuditMixin


def tangent_projection(U, G):
    cross = U.T @ G
    return G-U @ ((cross+cross.T)/2.)


def polar_retract(U, H, step):
    Y = U+float(step)*H
    values, vectors = np.linalg.eigh(Y.T @ Y)
    if not np.isfinite(values).all() or values.min() <= 0:
        raise ArithmeticError('Singular polar retraction')
    return Y @ ((vectors*(1./np.sqrt(values))) @ vectors.T)


def spectral_basis(T, a, current):
    """Maximize tr(diag(a²/(1+a²)) U'TU); deterministic axis/sign choices."""
    values, vectors = np.linalg.eigh((T+T.T)/2.)
    eigen_order = np.argsort(-values, kind='stable')
    axis_order = np.argsort(-np.asarray(a)**2, kind='stable')
    U = np.empty_like(current)
    for rank, axis in enumerate(axis_order):
        column = vectors[:, eigen_order[rank]].copy()
        overlap = float(column @ current[:, axis])
        if abs(overlap) > 1e-14:
            if overlap < 0: column *= -1
        elif column[np.argmax(np.abs(column))] < 0:
            column *= -1
        U[:, axis] = column
    rho = np.asarray(a)**2/(1.+np.asarray(a)**2)
    upper = float(np.dot(rho[axis_order], values[eigen_order[:len(a)]]))
    return U, upper


class _BasisCtx(_CenterCtx):
    basis_steps = 2
    basis_backtracks = 10
    basis_armijo = 1e-4

    def __init__(self, *args, **kwargs):
        self._fitting_U = None
        super().__init__(*args, **kwargs)
        self.stats.update(basis_phases=0, basis_acceptances=0,
                          basis_seconds=0., basis_numerical_rejections=0,
                          basis_joint_startup_proposals=0,
                          basis_joint_startup_acceptances=0)

    def _check_theta(self, th):
        if th.U.shape != (self.d, self.q) or not np.isfinite(th.U).all():
            raise ArithmeticError('Invalid shared frame')
        if np.max(np.abs(th.U.T @ th.U-np.eye(self.q))) > 1e-9:
            raise ArithmeticError('Shared frame is not orthonormal')
        if th.a.shape != (self.q,) or not np.isfinite(th.a).all() or np.any(th.a < 0):
            raise ArithmeticError('Invalid nonnegative role amplitudes')
        if self.arm == 'content' and th.alpha != 0:
            raise ValueError('Graph intercept active in content control')
        if self.arm in ('content', 'uniform') and (np.any(th.u) or np.any(th.v)):
            raise ValueError('Additive role rules active in restricted control')
        if self.arm != 'interaction' and np.any(th.M):
            raise ValueError('Interaction active outside interaction arm')

    def _effective_torch(self, a, u, v, M):
        actual = self._fitting_U if self._fitting_U is not None else self.th.U
        U = torch.as_tensor(actual, dtype=a.dtype, device=a.device)
        return U*a[None, :], a*u, a*v, a[:, None]*M*a[None, :]

    def _theta(self, z):
        a, u, v, M, alpha, ls = self._unpack(torch.as_tensor(z, dtype=torch.float64))
        actual = self._fitting_U if self._fitting_U is not None else self.th.U
        return CenterTheta(actual.copy(), a.detach().numpy().copy(),
                           u.detach().numpy().copy(), v.detach().numpy().copy(),
                           M.detach().numpy().copy(), float(alpha), float(ls))

    def _fit(self, start, maxiter=35):
        previous = self._fitting_U
        self._fitting_U = start.U.copy()
        try:
            return super()._fit(start, maxiter=maxiter)
        finally:
            self._fitting_U = previous

    def _identity(self, th):
        # Optimizer coordinates omit U; scoring identity must include it.
        return (np.ascontiguousarray(th.U, dtype=np.float64).tobytes(),
                np.ascontiguousarray(self._pack(th), dtype=np.float64).tobytes())

    def _solve(self, mem, th, initial=None, fresh=False):
        self._check_theta(th)
        if initial is not None:
            raise ValueError('Content-posterior initialization is fixed; no warm role state')
        key = (tuple(sorted(mem)), self._identity(th))
        if not fresh and key in self._solved:
            self.stats['inner_cache_hits'] += 1
            self._solved.move_to_end(key)
            return self._solved[key]
        state = solve_module(*self._input(mem), th.W, th.effective_u,
                             th.effective_v, th.effective_M, th.alpha,
                             th.log_s2, self.k0, initial=None, maxiter=200, tol=1e-8)
        self.stats['inner_solves'] += 1
        gradient = float(state.get('grad_inf', math.inf))
        self.stats['inner_max_gradient'] = max(self.stats['inner_max_gradient'], gradient)
        if state.get('cholesky_bound_hit', False) or not np.isfinite(state['bound']) or gradient > 1e-5:
            raise ArithmeticError(f'Unresolved inner role optimization: gradient={gradient:g}')
        self._solved[key] = state
        self._solved.move_to_end(key)
        while len(self._solved) > 512:
            self._solved.popitem(last=False)
        return state

    def _scatter(self):
        T = np.zeros((self.d, self.d))
        for mem in self.members.values():
            X = self.R[sorted(mem)]
            total = X.sum(0)
            T += X.T @ X-np.outer(total, total)/(self.k0+len(mem))
        return (T+T.T)/2.

    def _basis_states(self, th):
        return [(tuple(sorted(mem)), self._solve(mem, th))
                for mem in self.members.values()]

    def _fixed_basis_value(self, th, states, gradient=False):
        self._check_theta(th)
        U = torch.tensor(th.U, dtype=torch.float64, requires_grad=gradient)
        W = U*torch.as_tensor(th.a)[None, :]
        value = U.new_tensor(self._prior(th))
        for mem, state in states:
            value = value+evaluate_module(state, *self._input(mem), W,
                torch.as_tensor(th.effective_u), torch.as_tensor(th.effective_v),
                torch.as_tensor(th.effective_M), U.new_tensor(th.alpha),
                U.new_tensor(th.log_s2), self.k0)
        if not bool(torch.isfinite(value)):
            raise ArithmeticError('Nonfinite fixed-q frame score')
        if not gradient:
            return float(value.detach())
        G = torch.autograd.grad(value, U)[0].detach().numpy()
        if not np.isfinite(G).all():
            raise ArithmeticError('Nonfinite frame gradient')
        return float(value.detach()), G

    def _try_basis(self, U, kind, **extra):
        before = float(self.J_full())
        original = self.th
        candidate = self.th.copy()
        candidate.U = np.asarray(U, dtype=float).copy()
        record = dict(kind=kind, before=before, old_U=self.th.U.tolist(),
                      proposed_U=candidate.U.tolist(), accepted=False, **extra)
        try:
            score = float(self.J_full(candidate))
            record.update(score=score, delta=score-before, numerically_valid=True)
            if score > before+self.improvement_tol:
                self.th = candidate
                self._recache()
                after = float(self.J_full())
                if abs(after-score) > 1e-7+1e-10*abs(score):
                    raise ArithmeticError('Accepted frame changed on full recomputation')
                record['accepted'] = True
                self.stats['basis_acceptances'] += 1
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            if self.th is not original:
                self.th = original
                self._recache()
            record.update(numerically_valid=False, error=str(exc))
            self.stats['basis_numerical_rejections'] += 1
        return record

    def _basis_phase(self):
        before = float(self.J_full())
        record = dict(before=before, initial_U=self.th.U.tolist(), proposals=[],
                      budget=dict(spectral=1, tangent=self.basis_steps,
                                  backtracks_per_tangent=self.basis_backtracks,
                                  initial_step='0.25/max(1, FrobeniusNorm(H))',
                                  armijo=self.basis_armijo))
        U, upper = spectral_basis(self._scatter(), self.th.a, self.th.U)
        proposal = self._try_basis(U, 'spectral', conditional_content_trace_upper=upper)
        record['proposals'].append(proposal)
        for iteration in range(self.basis_steps):
            states = self._basis_states(self.th)
            fixed_before, G = self._fixed_basis_value(self.th, states, gradient=True)
            H = tangent_projection(self.th.U, G)
            norm = float(np.linalg.norm(H))
            tangent = dict(kind='tangent', iteration=iteration+1, tangent_norm=norm,
                           fixed_q_before=fixed_before, attempts=[], accepted=False)
            record['proposals'].append(tangent)
            if norm <= 1e-10:
                tangent['status'] = 'zero_tangent'
                break
            initial_step = .25/max(1., norm)
            for backtrack in range(self.basis_backtracks+1):
                step = initial_step*(.5**backtrack)
                trial = self.th.copy()
                attempt = dict(backtrack=backtrack, step=step)
                try:
                    trial.U = polar_retract(self.th.U, H, step)
                    fixed_score = self._fixed_basis_value(trial, states)
                    target = fixed_before+self.basis_armijo*step*norm**2
                    attempt.update(fixed_q_score=fixed_score, armijo_target=target,
                                   armijo_passed=bool(fixed_score >= target))
                    if fixed_score >= target:
                        accepted = self._try_basis(trial.U, 'tangent_candidate')
                        attempt.update(accepted)
                        if accepted['accepted']:
                            tangent['accepted'] = True
                            tangent['attempts'].append(attempt)
                            break
                except (ArithmeticError, np.linalg.LinAlgError) as exc:
                    attempt.update(numerically_valid=False, error=str(exc))
                    self.stats['basis_numerical_rejections'] += 1
                tangent['attempts'].append(attempt)
            if not tangent['accepted']:
                tangent['status'] = 'no_accepted_step_within_budget'
                break
        states = self._basis_states(self.th)
        _, G = self._fixed_basis_value(self.th, states, gradient=True)
        record.update(after=float(self.J_full()), final_U=self.th.U.tolist(),
                      final_tangent_norm=float(np.linalg.norm(tangent_projection(self.th.U, G))),
                      stationarity_claim=False,
                      scope='Capped shared-frame proposals, fixed current partition; no global-optimality claim')
        record['accepted'] = record['after'] > before+self.improvement_tol
        return record

    def _terminal_joint_start(self):
        """One predeclared spectral-frame/ones-scale terminal proposal only."""
        before = float(self.J_full())
        record = dict(eligible=bool(np.any(self.th.a < 1e-6)), before=before,
                      accepted=False, budget=dict(parameter_fits=1, maxiter=35),
                      source_U=self.th.U.tolist(),
                      scope='Terminal only; current Z, spectral U, unit amplitudes, zero graph, current variance')
        if not record['eligible']:
            record.update(after=before, status='no_inactive_amplitude')
            return record
        current = self.th
        start = self._zero_graph(current)
        start.a[:] = 1.
        start.U, upper = spectral_basis(self._scatter(), start.a, current.U)
        self.stats['basis_joint_startup_proposals'] += 1
        self.stats['amplitude_startup_proposals'] += 1
        score, fitted, attempt = self._recorded_fit('spectral_ones_zero_graph', start)
        record.update(attempt=attempt, conditional_content_trace_upper=upper)
        if math.isfinite(score) and score > before+self.improvement_tol:
            try:
                self.th = fitted
                self._recache()
                after = float(self.J_full())
                if abs(after-score) > 1e-7+1e-10*abs(score):
                    raise ArithmeticError('Joint frame/scale candidate changed on recomputation')
                record['accepted'] = True
                self.stats['basis_joint_startup_acceptances'] += 1
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                self.th = current
                self._recache()
                record.update(numerically_valid=False, error=str(exc))
                self.stats['basis_numerical_rejections'] += 1
        record.update(after=float(self.J_full()), rule_after=self._snapshot(self.th))
        return record

    def theta_phase(self, max_rounds=2, tol=1e-5, terminal_restart=False):
        changed = super().theta_phase(max_rounds=max_rounds, tol=tol,
                                      terminal_restart=terminal_restart)
        phase = self.parameter_phase_records[-1]
        phase['theta_only_after'] = phase['after']
        phase['theta_only_changed'] = bool(changed)
        phase['theta_only_rule_after'] = self._snapshot(self.th)
        began = time.time()
        joint = self._terminal_joint_start() if terminal_restart else None
        joint_changed = bool(joint and joint['accepted'])
        phase['basis_input_after'] = float(self.J_full())
        basis = self._basis_phase()
        elapsed = time.time()-began
        self.stats['basis_phases'] += 1
        self.stats['basis_seconds'] += elapsed
        self.stats['theta_seconds'] += elapsed
        if terminal_restart and not changed and (joint_changed or basis['accepted']):
            self.stats['terminal_restart_acceptances'] += 1
        changed = bool(changed or joint_changed or basis['accepted'])
        phase.update(basis_proposals=basis, terminal_joint_basis_start=joint,
                     after=float(self.J_full()),
                     accepted=changed, rule_after=self._snapshot(self.th),
                     seconds=phase['seconds']+elapsed,
                     scope='Original fixed-frame parameter fits, then shared spectral/tangent frame proposals at fixed partition')
        phase['delta'] = phase['after']-phase['before']
        return changed

    def run(self):
        result = super().run()
        result['theta'].update(U_fixed=False, U_trainable=True,
            U_prior='Uniform Stiefel frame relative to manifold volume; no coordinate prior or Jacobian',
            U_degrees_of_freedom=self.d*self.q-self.q*(self.q+1)//2,
            U_orthogonality_error=float(np.max(np.abs(self.th.U.T @ self.th.U-np.eye(self.q)))))
        result['parameter_optimizer_scope'] += ('; shared U spectral proposal plus at most two polar tangent steps per phase; '
            'one additional spectral-frame/unit-amplitude/zero-graph terminal fit when any amplitude is inactive')
        return result


class BasisCtx(SearchAuditMixin, _BasisCtx):
    improvement_tol = 1e-5
