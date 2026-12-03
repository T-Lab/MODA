"""Same source-only likelihood/search; tighter curvature approximation."""
import math
import time
import json
import numpy as np
import torch
from scipy.optimize import minimize
from relative_model import _RelativeCtx
from search_audit import SearchAuditMixin
from basis_model import _BasisCtx
from center_model import _CenterCtx
from factorial_core import solve_module
from factorial_evaluate import evaluate_module

class FactorialCtx(SearchAuditMixin, _RelativeCtx):
    improvement_tol = 1e-5
    def __init__(self, *args, variant='both', progress_path=None, **kwargs):
        if variant not in ('neither', 'intercept', 'role', 'both'):
            raise ValueError(variant)
        self.variant = variant
        self.use_role = variant in ('role', 'both')
        self.use_intercept = variant in ('intercept', 'both')
        self.progress_path = progress_path
        self._last_progress = 0.
        super().__init__(*args, arm='interaction', **kwargs)

    def _pack(self, th):
        return np.r_[th.a if self.use_role else np.zeros(self.q), th.log_s2,
                     th.u if self.use_role else np.zeros(self.q),
                     th.alpha if self.use_intercept else 0.]

    def _unpack(self, z):
        if z.numel() != 2*self.q+2:
            raise ValueError('Wrong factorial coordinates')
        a = z[:self.q] if self.use_role else z[:self.q]*0
        ls = z[self.q]
        u = z[self.q+1:2*self.q+1] if self.use_role else z[self.q+1:2*self.q+1]*0
        alpha = z[-1] if self.use_intercept else z[-1]*0
        return a,u,z.new_zeros(self.q),z.new_zeros((self.q,self.q)),alpha,ls

    def _check_theta(self, th):
        _BasisCtx._check_theta(self, th)
        if np.any(th.v) or np.any(th.M):
            raise ValueError('Target and bilinear role terms disabled')
        if not self.use_role and (np.any(th.a) or np.any(th.u)):
            raise ValueError('Role disabled in this control')
        if not self.use_intercept and th.alpha != 0:
            raise ValueError('Intercept disabled in this control')

    def _recorded_fit(self, kind, start):
        start = start.copy()
        if not self.use_role:
            start.a[:] = 0; start.u[:] = 0
        if not self.use_intercept:
            start.alpha = 0.
        return super()._recorded_fit(kind, start)

    def _cand(self, k):
        # Content and cluster centers do not depend on theta. Refresh only
        # after a membership edit, whose new IDs increment self.next.
        version=(id(self.members), self.next, len(self.members))
        if getattr(self, '_candidate_version', None)!=version:
            keys=list(self.members)
            self._candidate_keys=keys
            self._candidate_index={key:i for i,key in enumerate(keys)}
            self._candidate_centers=np.array([self.R[self.members[c]].mean(0) for c in keys])
            self._candidate_version=version
        out={self.z[j] for i in self.members[k] for j in self.nb[i]}
        position=self._candidate_index[k]
        mask=np.arange(len(self._candidate_keys))!=position
        keys=[c for c in self._candidate_keys if c!=k]
        if keys:
            M=self._candidate_centers[mask]
            c0=self._candidate_centers[position]
            sim=M@c0/(np.linalg.norm(M,axis=1)*np.linalg.norm(c0)+1e-12)
            out|={keys[i] for i in np.argsort(-sim)[:self.knn]}
        out.discard(k)
        return out

    def _progress(self, stage):
        now=time.monotonic()
        if now-self._last_progress<20:
            return
        self._last_progress=now
        row=dict(stage=stage, K=len(self.members), z=list(self.z),
                 elapsed=now-self._audit_started, J=float(self.J()),
                 inner_solves=self.stats['inner_solves'], theta_phases=self.stats['theta_updates'])
        self.log('progress '+json.dumps({k:v for k,v in row.items() if k!='z'}))
        if self.progress_path is not None:
            from pathlib import Path
            path=Path(self.progress_path)
            temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(row)+'\n')
            temp.replace(path)

    def _apply(self, payload):
        result=super()._apply(payload)
        self._progress('accepted_partition')
        return result

    def theta_phase(self, *args, **kwargs):
        self._progress('before_shared_fit')
        result=super().theta_phase(*args, **kwargs)
        self._progress('after_shared_fit')
        return result

    def _terms(self, mem, th=None, fresh=False):
        key=tuple(sorted(mem));current=th is None;th=th or self.th
        if current and not fresh and key in self._score_memo:
            return self._score_memo[key]
        if len(key)==1:
            self.stats['evals']+=1
            x=self.R[key[0]]
            score=(-self.d/2*(math.log(2*math.pi)+th.log_s2+math.log1p(1/self.k0))
                   -float(x@x)/(2*(1+1/self.k0))*math.exp(-th.log_s2))
            value=(score,0.)
            if current and not fresh:self._score_memo[key]=value
            return value
        state=self._solve(key,th,fresh=fresh)
        score=float(state['bound'])
        if not math.isfinite(score):raise ArithmeticError('Nonfinite module score')
        self.stats['evals']+=1
        value=(score,0.)
        if current and not fresh:self._score_memo[key]=value
        return value

    def _solve(self, mem, th, initial=None, fresh=False):
        # Same parent cache, initialization policy, counters and residual gate;
        # only the exact computation of the M=0 optimum is specialized.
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

    def _basis_states(self, th):
        return [(tuple(sorted(mem)), self._solve(mem, th))
                for mem in self.members.values() if len(mem)>1]

    def _fixed_basis_value(self, th, states, gradient=False):
        self._check_theta(th)
        U = torch.tensor(th.U, dtype=torch.float64, requires_grad=gradient)
        W = U*torch.as_tensor(th.a)[None, :]
        singleton_ids=[m[0] for m in self.members.values() if len(m)==1]
        squares=float(np.sum(self.R[singleton_ids]**2))
        constant=(-len(singleton_ids)*self.d/2*(math.log(2*math.pi)+th.log_s2+math.log1p(1/self.k0))
                  -squares/(2*(1+1/self.k0))*math.exp(-th.log_s2))
        value = U.new_tensor(self._prior(th)+constant)+U.sum()*0
        for mem, state in states:
            if len(mem)==1:continue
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
        mems = [sorted(m) for m in self.members.values() if len(m)>1]
        singleton_ids = [m[0] for m in self.members.values() if len(m)==1]
        singleton_count = len(singleton_ids)
        singleton_squares = float(np.sum(self.R[singleton_ids]**2))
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
            value = (-singleton_count*self.d/2*(math.log(2*math.pi)+ls+math.log1p(1/self.k0))
                     -singleton_squares/(2*(1+1/self.k0))*torch.exp(-ls))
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
            bounds = ([(0., None) if self.use_role else (0., 0.)]*self.q + [(None, None)]
                      +[(None, None) if self.use_role else (0., 0.)]*self.q
                      +[(None, None) if self.use_intercept else (0., 0.)])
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
        result=super().run()
        result.update(variant=self.variant, role_enabled=self.use_role,
            intercept_enabled=self.use_intercept,
            approximation_variant='tight_source_curvature_1_over_8',
            graph_rule='logit(i,j)=(alpha+u_base^T h_i) 1[z_i=z_j]',
            interpretation='Factorial test: alpha is shared baseline tendency; contextual role gives table deviations. No arbitrary relation weight.',
            status='complete')
        result['theta'].update(alpha_free_parameter=self.use_intercept,
            a_trainable=self.use_role, U_trainable=self.use_role,
            base_parameter_prior='active a~HalfNormal(1), u and alpha~N(0,1); shared sigma2~IG; disabled blocks fixed exactly zero')
        self._check_theta(self.th)
        return result
