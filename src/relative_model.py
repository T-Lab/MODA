"""Context-relative table roles, with the learned global frame protocol unchanged.

Raw r_i are iid N(0,I); only P_C r enters either likelihood. Actual roles are
h=(P_C kron diag(a))r, and the center prior is sigma² I/kappa0. This is a
different model, not a gauge change: two-table roles must be opposite, role
positions change with the candidate environment, and prior bilinear means
contain the size-dependent offset -tr(diag(a) M diag(a))/n for distinct tables.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.optimize import minimize

from basis_model import _BasisCtx
from search_audit import SearchAuditMixin
from relative_core import solve_module, evaluate_module


class _RelativeCtx(_BasisCtx):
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
            raise ArithmeticError(f'Unresolved relative-role optimization: gradient={gradient:g}')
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

    def _scatter(self):
        T = np.zeros((self.d, self.d))
        for mem in self.members.values():
            X = self.R[sorted(mem)]
            centered = X-X.mean(0)
            T += centered.T @ centered
        return (T+T.T)/2.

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
            raise ArithmeticError('Nonfinite relative-role fixed-q frame score')
        if not gradient:
            return float(value.detach())
        G = torch.autograd.grad(value, U)[0].detach().numpy()
        if not np.isfinite(G).all():
            raise ArithmeticError('Nonfinite relative-role frame gradient')
        return float(value.detach()), G

    def _fit(self, start, maxiter=35):
        # Both older parent implementations contain direct core references;
        # keep this explicit so every objective and gradient uses relative_core.
        previous_U = self._fitting_U
        self._fitting_U = start.U.copy()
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
                value = value+evaluate_module(state, *self._input(mem),
                    W, eu, ev, eM, alpha, ls, self.k0)
            value = value-.5*(a*a).sum()-.5*(u*u).sum()-.5*(v*v).sum()-.5*(M*M).sum()-.5*alpha**2
            value = value-(self.a0+1)*ls-self.b0*torch.exp(-ls)
            derivative = torch.autograd.grad(-value, vec)[0].detach().numpy()
            if not bool(torch.isfinite(value)) or not np.isfinite(derivative).all():
                raise ArithmeticError('Nonfinite relative-role shared-parameter value/gradient')
            return -float(value.detach()), derivative

        try:
            packed = self._pack(start)
            bounds = [(0., None)]*self.q+[(None, None)]*(len(packed)-self.q)
            opt = minimize(fg, packed, jac=True, method='L-BFGS-B', bounds=bounds,
                           options=dict(maxiter=maxiter, gtol=1e-6, ftol=1e-11, maxls=25))
            new = self._theta(opt.x)
            score = self.J_full(new)
            projected = np.asarray(opt.jac, float).copy()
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
        finally:
            self._fitting_U = previous_U

    def run(self):
        result = super().run()
        for row in result['module_posteriors']:
            n = len(row['members'])
            P = np.eye(n)-np.ones((n, n))/n
            transform = np.kron(P, np.diag(self.th.a))
            raw = np.asarray(row['mean'])
            covariance = np.asarray(row['covariance'])
            semantic = np.asarray(row['semantic_mean'])
            hmean = transform @ raw
            hcovariance = transform @ covariance @ transform.T
            hsemantic = transform @ semantic
            common = np.kron(np.ones((1, n))/np.sqrt(n), np.eye(self.q))
            relative = np.kron(P, np.eye(self.q))
            row.update(h_mean=hmean.tolist(), h_covariance=hcovariance.tolist(),
                semantic_h_mean=hsemantic.tolist(),
                h_mean_rms_change=float(np.sqrt(np.mean((hmean-hsemantic)**2))),
                raw_common_mean=(common @ raw).tolist(),
                raw_common_covariance=(common @ covariance @ common.T).tolist(),
                raw_common_relative_cross_max=float(np.max(np.abs(common @ covariance @ relative))),
                actual_role_definition='h=(P_C kron diag(a))r, P_C=I-11T/n_C; only relative table roles enter either likelihood')
        result['theta']['center_prior'] = 'sigma2*I/kappa0'
        result.update(role_scope='Raw iid standardized latents; h_i=diag(a)(r_i-mean_C r) jointly inferred under current module content and graph; common raw mode remains prior',
            relative_role_limitations='Not a gauge: singleton roles are zero; two-table roles are opposite; changing a module changes relative positions; the bilinear prior has a module-size-dependent trace offset',
            spectrum_scope='Shared U proposals use only sum_C X_C.T P_C X_C; module means remain governed by the isotropic center prior',
            posterior_coordinate_system='raw iid table roles; common and relative modes distinguished in the saved archive')
        return result


class RelativeCtx(SearchAuditMixin, _RelativeCtx):
    improvement_tol = 1e-5
