"""Shared nonnegative role amplitudes coupled across content and FK effects.

Centre prior is N(0, sigma² (I+WWᵀ)/kappa0), sharing the semantic residual covariance. This is the sole probabilistic change from coupled_model. Only the global coordinate basis U is fixed.  Standard roles r have iid N(0,I)
priors; the actual contextual roles are h=diag(a)r.  W=U diag(a), effective
sender/receiver coefficients are diag(a)u and diag(a)v, and the effective
interaction is diag(a)Mdiag(a).  Priors are on a and the BASE graph rules.

An exactly zero amplitude disables that axis in both likelihoods.  Proper
priors penalize, but do not forbid, a small amplitude compensated by large
base graph coefficients.  This is a local variational/MAP search, not an
exact marginal-evidence or global-optimum calculation.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from ctxrole import CtxRole
from search_audit import SearchAuditMixin
from center_core import solve_module, evaluate_module


@dataclass
class CenterTheta:
    U: np.ndarray
    a: np.ndarray
    u: np.ndarray
    v: np.ndarray
    M: np.ndarray
    alpha: float
    log_s2: float

    @property
    def W(self):
        return self.U*self.a[None, :]

    @property
    def effective_u(self):
        return self.a*self.u

    @property
    def effective_v(self):
        return self.a*self.v

    @property
    def effective_M(self):
        return self.a[:, None]*self.M*self.a[None, :]

    def copy(self):
        return CenterTheta(self.U.copy(), self.a.copy(), self.u.copy(),
                            self.v.copy(), self.M.copy(), self.alpha, self.log_s2)


class _CenterCtx(CtxRole):
    improvement_tol = 1e-5

    def __init__(self, X, edges, arm='interaction', q=3, k0=5., knn=5,
                 log=None, **kwargs):
        if kwargs:
            raise TypeError(f'Unknown options: {sorted(kwargs)}')
        if arm not in ('content', 'uniform', 'additive', 'interaction'):
            raise ValueError(arm)
        X = np.asarray(X, dtype=float)
        self.n, self.d = X.shape
        self.R = X-X.mean(0)
        self.k0, self.q = float(k0), min(int(q), self.d)
        self.knn, self.upd = int(knn), 'each'
        self.log, self.arm = log or (lambda text: None), arm
        self.a0, self.b0 = 1., float(np.mean(self.R**2))
        if self.b0 <= 0 or not np.isfinite(X).all() or self.q < 1:
            raise ValueError('Invalid content input or role dimension')
        self.fixed_U = np.eye(self.d, self.q)
        self.out = [set() for _ in X]
        self.nb = [set() for _ in X]
        incoming = [set() for _ in X]
        for i, j in edges:
            if not (0 <= i < self.n and 0 <= j < self.n):
                raise ValueError('Invalid table index')
            if i != j:
                self.out[i].add(j)
                self.nb[i].add(j)
                self.nb[j].add(i)
                incoming[j].add(i)
        self.bw = np.array([1.+len(s) for s in incoming])
        self.Btot = float(self.bw.sum())
        self.dout = np.array([len(s) for s in self.out], dtype=float)
        # a=0: pure content singleton marginal with centre prior integrated.
        phi = float(np.sum(self.R**2)/(1.+1./self.k0))
        s2 = (self.b0+.5*phi)/(self.a0+1.+self.n*self.d/2.)
        self.th = CenterTheta(self.fixed_U.copy(), np.zeros(self.q),
                               np.zeros(self.q), np.zeros(self.q),
                               np.zeros((self.q, self.q)), 0., math.log(s2))
        self.z = list(range(self.n))
        self.members = {i: [i] for i in range(self.n)}
        self.next = self.n
        self.stats = dict(theta_updates=0, theta_seconds=0., evals=0,
                          inner_solves=0, inner_cache_hits=0,
                          inner_max_gradient=0., optimizer_statuses=[],
                          rejected_numerical=0, numerical_reasons=[],
                          amplitude_startup_proposals=0,
                          terminal_restart_phases=0, terminal_restart_acceptances=0)
        self._module_input, self._score_memo = {}, {}
        self._solved = OrderedDict()
        self.parameter_phase_records = []
        self.terminal_restart_attempts = []
        self._recache()

    def _input(self, mem):
        key = tuple(sorted(mem))
        if key not in self._module_input:
            position = {i: k for k, i in enumerate(key)}
            counts = np.zeros((len(key), len(key)))
            for i in key:
                for j in self.out[i]:
                    if j in position:
                        counts[position[i], position[j]] += 1.
            dout = self.dout[list(key)]
            if self.arm == 'content':
                counts = np.zeros_like(counts)
                dout = np.zeros_like(dout)
            self._module_input[key] = (self.R[list(key)], self.bw[list(key)],
                                      self.Btot, counts, dout)
        return self._module_input[key]

    def _pack(self, th):
        pieces = [th.a, np.array([th.log_s2])]
        if self.arm != 'content':
            pieces.append(np.array([th.alpha]))
        if self.arm in ('additive', 'interaction'):
            pieces.extend((th.u, th.v))
        if self.arm == 'interaction':
            pieces.append(th.M.ravel())
        return np.concatenate(pieces)

    def _unpack(self, z):
        a, ls, off = z[:self.q], z[self.q], self.q+1
        alpha = z[off] if self.arm != 'content' else z.new_zeros(())
        off += int(self.arm != 'content')
        if self.arm in ('additive', 'interaction'):
            u, v = z[off:off+self.q], z[off+self.q:off+2*self.q]
            off += 2*self.q
        else:
            u, v = z.new_zeros(self.q), z.new_zeros(self.q)
        M = z[off:].reshape(self.q, self.q) if self.arm == 'interaction' else z.new_zeros((self.q, self.q))
        return a, u, v, M, alpha, ls

    def _effective_torch(self, a, u, v, M):
        U = torch.as_tensor(self.fixed_U, dtype=a.dtype, device=a.device)
        return U*a[None, :], a*u, a*v, a[:, None]*M*a[None, :]

    def _theta(self, z):
        a, u, v, M, alpha, ls = self._unpack(torch.as_tensor(z, dtype=torch.float64))
        return CenterTheta(self.fixed_U.copy(), a.detach().numpy().copy(),
                            u.detach().numpy().copy(), v.detach().numpy().copy(),
                            M.detach().numpy().copy(), float(alpha), float(ls))

    def _check_theta(self, th):
        if not np.array_equal(th.U, self.fixed_U):
            raise ValueError('Fixed global role-coordinate basis changed')
        if th.a.shape != (self.q,) or not np.isfinite(th.a).all() or np.any(th.a < 0):
            raise ArithmeticError('Invalid nonnegative role amplitudes')
        if self.arm == 'content' and th.alpha != 0:
            raise ValueError('Graph intercept active in content control')
        if self.arm in ('content', 'uniform') and (np.any(th.u) or np.any(th.v)):
            raise ValueError('Additive role rules active in restricted control')
        if self.arm != 'interaction' and np.any(th.M):
            raise ValueError('Interaction active outside interaction arm')

    def _solve(self, mem, th, initial=None, fresh=False):
        self._check_theta(th)
        if initial is not None:
            raise ValueError('Content-posterior initialization is fixed; no warm role state')
        key = (tuple(sorted(mem)), self._pack(th).tobytes())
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

    def _eval(self, mem, state, th):
        return evaluate_module(state, *self._input(mem),
                               torch.as_tensor(th.W), torch.as_tensor(th.effective_u),
                               torch.as_tensor(th.effective_v), torch.as_tensor(th.effective_M),
                               torch.as_tensor(th.alpha), torch.as_tensor(th.log_s2), self.k0)

    def _terms(self, mem, th=None, fresh=False):
        key = tuple(sorted(mem))
        current = th is None
        th = th or self.th
        if current and not fresh and key in self._score_memo:
            return self._score_memo[key]
        state = self._solve(key, th, fresh=fresh)
        with torch.no_grad():
            score = float(self._eval(key, state, th))
        if not math.isfinite(score) or abs(score-float(state['bound'])) > 1e-7:
            raise ArithmeticError('Module bound failed fresh evaluation')
        self.stats['evals'] += 1
        value = (score, 0.)
        if current and not fresh:
            self._score_memo[key] = value
        return value

    def _prior(self, th):
        self._check_theta(th)
        return (-.5*np.sum(th.a**2)-.5*np.sum(th.u**2)-.5*np.sum(th.v**2)
                -.5*np.sum(th.M**2)-.5*th.alpha**2
                -(self.a0+1)*th.log_s2-self.b0*math.exp(-th.log_s2))

    def _J(self, Sphi, Sld, th=None):
        return Sphi+self._prior(th or self.th)

    def _recache(self):
        self._score_memo = {}
        self.cache = {k: self._terms(m) for k, m in self.members.items()}
        self.Sphi, self.Sld = sum(p for p, _ in self.cache.values()), 0.

    def J_full(self, th=None):
        th = th or self.th
        return sum(self._terms(m, th, fresh=True)[0] for m in self.members.values())+self._prior(th)

    def _fit(self, start, maxiter=35):
        mems = [sorted(m) for m in self.members.values()]
        calls = 0

        def fg(z):
            nonlocal calls
            calls += 1
            vec = torch.tensor(z, dtype=torch.float64, requires_grad=True)
            a, u, v, M, alpha, ls = self._unpack(vec)
            W, eu, ev, eM = self._effective_torch(a, u, v, M)
            th = self._theta(z)
            if abs(th.log_s2) > 100:
                raise ArithmeticError('Variance outside numerical range')
            value = vec.new_zeros(())
            for mem in mems:
                state = self._solve(mem, th)
                value = value+evaluate_module(state, *self._input(mem), W, eu, ev, eM, alpha, ls, self.k0)
            # Density in BASE a/u/v/M and sigma²: no transformation Jacobian.
            value = value-.5*(a*a).sum()-.5*(u*u).sum()-.5*(v*v).sum()-.5*(M*M).sum()-.5*alpha**2
            value = value-(self.a0+1)*ls-self.b0*torch.exp(-ls)
            gradient = torch.autograd.grad(-value, vec)[0].detach().numpy()
            if not bool(torch.isfinite(value)) or not np.isfinite(gradient).all():
                raise ArithmeticError('Nonfinite shared-rule value or gradient')
            return -float(value.detach()), gradient

        try:
            packed = self._pack(start)
            bounds = [(0., None)]*self.q+[(None, None)]*(len(packed)-self.q)
            opt = minimize(fg, packed, jac=True, method='L-BFGS-B', bounds=bounds,
                           options=dict(maxiter=maxiter, gtol=1e-6, ftol=1e-11, maxls=25))
            new = self._theta(opt.x)
            score = self.J_full(new)
            projected = np.asarray(opt.jac, float).copy()
            # At a lower bound, a positive minimization derivative satisfies
            # first-order KKT; retain raw and projected diagnostics separately.
            blocked = (np.asarray(opt.x[:self.q]) <= 1e-12) & (projected[:self.q] > 0)
            projected[:self.q][blocked] = 0.
            self.stats['optimizer_statuses'].append(dict(success=bool(opt.success),
                status=int(opt.status), iterations=int(opt.nit), calls=calls,
                gradient=float(np.max(np.abs(opt.jac))),
                projected_gradient=float(np.max(np.abs(projected))),
                amplitude_lower_bound_axes=np.flatnonzero(np.asarray(opt.x[:self.q]) <= 1e-12).tolist(),
                message=str(opt.message)))
            return score, new
        except (ArithmeticError, np.linalg.LinAlgError) as error:
            self.stats['rejected_numerical'] += 1
            self.stats['numerical_reasons'].append(str(error))
            return -math.inf, start

    def _snapshot(self, th):
        return dict(U=th.U.tolist(), a=th.a.tolist(),
                    base=dict(u=th.u.tolist(), v=th.v.tolist(), M=th.M.tolist()),
                    W=th.W.tolist(), u=th.effective_u.tolist(), v=th.effective_v.tolist(),
                    M=th.effective_M.tolist(), alpha=float(th.alpha), log_s2=float(th.log_s2))

    @staticmethod
    def _zero_graph(th):
        new = th.copy()
        new.alpha = 0.
        new.u[:] = 0.
        new.v[:] = 0.
        new.M[:] = 0.
        return new

    def _recorded_fit(self, kind, start):
        began = time.time()
        previous_status = len(self.stats['optimizer_statuses'])
        previous_rejections = self.stats['rejected_numerical']
        score, fitted = self._fit(start)
        valid = math.isfinite(score)
        record = dict(start_kind=kind, initial=self._snapshot(start),
                      score=float(score) if valid else None,
                      fitted=self._snapshot(fitted) if valid else None,
                      numerically_valid=valid,
                      optimizer_statuses=self.stats['optimizer_statuses'][previous_status:],
                      rejected_numerical_proposals=self.stats['rejected_numerical']-previous_rejections,
                      seconds=time.time()-began)
        return score, fitted, record

    def theta_phase(self, max_rounds=2, tol=1e-5, terminal_restart=False):
        began = time.time()
        self.stats['theta_updates'] += 1
        before = float(self.J_full())
        cur, changed = before, False
        phase = dict(phase=len(self.parameter_phase_records)+1,
                     kind='terminal' if terminal_restart else 'ordinary',
                     before=before, K=len(self.members), z=list(self.z),
                     rule_before=self._snapshot(self.th), rounds=[])
        if terminal_restart:
            self.stats['terminal_restart_phases'] += 1
            rounds = 1
        else:
            rounds = max_rounds
        for iteration in range(rounds):
            current = self.th.copy()
            starts = [('current', current)]
            if terminal_restart:
                zeros = self._zero_graph(current)
                zeros.a[:] = 0.
                ones = self._zero_graph(current)
                ones.a[:] = 1.
                starts.extend([('zero_amplitudes_zero_graph', zeros), ('ones_amplitudes_zero_graph', ones)])
                self.stats['amplitude_startup_proposals'] += 2
            elif iteration == 0 and np.any(current.a < 1e-6):
                ones = self._zero_graph(current)
                ones.a[:] = 1.
                starts.append(('ones_amplitudes_zero_graph', ones))
                self.stats['amplitude_startup_proposals'] += 1
            best_score, best_theta, winner = cur, self.th, None
            attempts = []
            for kind, start in starts:
                score, fitted, attempt = self._recorded_fit(kind, start)
                attempts.append(attempt)
                if score > best_score:
                    best_score, best_theta, winner = float(score), fitted, kind
            accepted = bool(best_score > cur+tol)
            step = dict(iteration=iteration+1, before=cur, attempts=attempts,
                        best_proposed_score=best_score, accepted=accepted,
                        selected_start=winner if accepted else None)
            if accepted:
                self.th = best_theta
                self._recache()
                cur = float(self.J_full())
                if cur < step['before']-(1e-7+1e-10*max(abs(cur), abs(step['before']))):
                    raise ArithmeticError('Accepted rule proposal decreased complete objective')
                changed = True
            step['after'] = cur
            phase['rounds'].append(step)
            if not accepted:
                break
        if terminal_restart and changed:
            self.stats['terminal_restart_acceptances'] += 1
        phase.update(after=cur, accepted=bool(changed), delta=cur-before,
                     rule_after=self._snapshot(self.th), seconds=time.time()-began,
                     scope='Same complete objective, fixed current partition, capped local shared-parameter fits')
        self.parameter_phase_records.append(phase)
        if terminal_restart:
            self.terminal_restart_attempts.append(phase)
        self.stats['theta_seconds'] += phase['seconds']
        return changed

    def run(self):
        if self.z != list(range(self.n)) or self.members != {i: [i] for i in range(self.n)}:
            raise ValueError('Only the original singleton initialization is allowed')
        began = time.time()
        self.accepted, rounds = 0, 0
        while True:
            rounds += 1
            merges, moves = self.merge_phase(), self.move_phase()
            changed = self.theta_phase()
            self.log(f'round {rounds}: merges={merges} moves={moves} theta={changed} '
                     f'K={len(self.members)} J={self.J():.7g} '
                     f'a={np.array2string(self.th.a, precision=3)} '
                     f'|M_eff|={np.linalg.norm(self.th.effective_M):.4g} elapsed={time.time()-began:.1f}s')
            if not (merges or moves or changed):
                if not self.theta_phase(terminal_restart=True):
                    break
        posts = []
        for mem in sorted(self.members.values(), key=lambda x: tuple(sorted(x))):
            mem = sorted(mem)
            state = self._solve(mem, self.th, fresh=True)
            semantic = self._solve(mem, self._zero_graph(self.th))
            scale = np.tile(self.th.a, len(mem))
            hmean = scale*state['mean']
            hcov = scale[:, None]*state['covariance']*scale[None, :]
            row = {key: value.tolist() if isinstance(value, np.ndarray) else value
                   for key, value in state.items()}
            row.update(members=mem, h_mean=hmean.tolist(), h_covariance=hcov.tolist(),
                       semantic_mean=semantic['mean'].tolist(),
                       semantic_h_mean=(scale*semantic['mean']).tolist(),
                       mean_rms_change=float(np.sqrt(np.mean((state['mean']-semantic['mean'])**2))),
                       h_mean_rms_change=float(np.sqrt(np.mean((hmean-scale*semantic['mean'])**2))),
                       actual_role_definition='h_i=diag(a)r_i; h covariance may be singular when an amplitude is zero')
            posts.append(row)
        theta = self._snapshot(self.th)
        theta.update(center_prior='sigma2*(I+W@W.T)/kappa0', W_fixed=False, U_fixed=True, a_trainable=True,
                     W_singular_values=np.linalg.svd(self.th.W, compute_uv=False).tolist(),
                     sigma2=math.exp(self.th.log_s2),
                     base_parameter_prior='a~HalfNormal(1); base u,v,M,alpha~N(0,1); no transformation Jacobian')
        return dict(z=list(self.z), K=len(self.members), J=self.J(),
                    seconds=time.time()-began, rounds=rounds,
                    audit_error=abs(self.J()-self.J_full()), theta=theta,
                    stats=self.stats, module_posteriors=posts,
                    parameter_phase_records=self.parameter_phase_records,
                    terminal_restart_attempts=self.terminal_restart_attempts,
                    objective_kind='Gaussian_variational_ELBO_with_LSE_global_curvature_lower_bound_and_MAP_priors',
                    parameter_optimizer_scope='Nonnegative shared-amplitude local MAP with current/ones ordinary and current/zero/ones terminal proposals; not a global optimum',
                    role_scope='iid standardized table latents; actual h=diag(a)r jointly conditioned on current module content and graph; no labels or zero-sum constraint',
                    scale_coupling_scope='Exact zero closes both likelihood paths; proper priors discourage but do not prohibit finite near-zero compensation by large base graph coefficients')


class CenterCtx(SearchAuditMixin, _CenterCtx):
    improvement_tol = 1e-5
