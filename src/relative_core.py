"""Relative contextual table roles with an isotropic integrated module centre.

Raw r_i are iid N(0,I); the observed roles are P_C r with P_C=I-11'/n.
The caller supplies W=U diag(a) and effective graph coefficients already
containing diag(a). Thus h=diag(a)(r_i-mean_C r). Only the projected roles
enter either likelihood. The centre prior is N(0,sigma² I/kappa0).

This is a substantive relative-position constraint, not a gauge transform
of the iid-role model: bilinear graph logits are not translation invariant.
In particular, prior E[h_i' M h_j]=-tr(M diag(a²))/n for i!=j, which can
act as a module-size-dependent internal intercept. No performance claim
follows from this implementation.

The full SPD raw Gaussian posterior and its entropy are retained. Singular
projected-role covariance is used only in graph moments, never inverted.
Content evidence is exact; the graph objective remains the parent's Gaussian
variational ELBO with the same normalized-target curvature lower bound.
Shared parameters and their priors are handled by the outer model.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.optimize import minimize


def _t(x):
    return x.to(dtype=torch.float64) if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.float64)


def _require_loading(W):
    """Finite shape check; the model wrapper must enforce cross-channel coupling."""
    if W.ndim != 2 or W.shape[1] < 1 or W.shape[1] > W.shape[0]:
        raise ValueError('W must have shape (content dimension, positive role dimension)')
    if not bool(torch.all(torch.isfinite(W))):
        raise ValueError('Nonfinite semantic loading')


def content_posterior_torch(Xm, W, log_s2, k0=5.):
    """Exact content marginal and full raw-role Gaussian posterior.

    Cov(vec X)/sigma² = I_n⊗I_d + (11'/kappa0)⊗I_d + P_C⊗WW'.
    The module mean has covariance sigma²(1+n/kappa0)I_d; its n-1
    orthogonal contrast directions have covariance sigma²(I_d+WW').
    The raw common-role mode remains its independent standard normal prior.
    """
    X, W, ls = _t(Xm), _t(W), _t(log_s2)
    _require_loading(W)
    if X.ndim != 2 or len(X) < 1 or X.shape[1] != W.shape[0]:
        raise ValueError('Inconsistent content and loading shapes')
    if not math.isfinite(float(k0)) or k0 <= 0:
        raise ValueError('k0 must be finite and positive')
    if ls.numel() != 1 or not bool(torch.all(torch.isfinite(X))) or not bool(torch.isfinite(ls)):
        raise ValueError('Nonfinite content or invalid scalar log_s2')
    n, d = X.shape
    q = W.shape[1]
    Id = torch.eye(d, dtype=X.dtype, device=X.device)
    P = torch.eye(n, dtype=X.dtype, device=X.device)-X.new_ones((n, n))/n
    Sigma = Id+W @ W.T
    LSigma = torch.linalg.cholesky(Sigma)
    H = torch.eye(n*q, dtype=X.dtype, device=X.device)+torch.kron(P.contiguous(), (W.T @ W).contiguous())
    H = .5*(H+H.T)
    LH = torch.linalg.cholesky(H)
    sigma = torch.exp(ls/2)
    if not bool(torch.isfinite(sigma)) or not bool(sigma > 0):
        raise FloatingPointError('Noise scale underflow/overflow')
    xbar = X.mean(0)
    within = X-xbar[None, :]
    rhs = (within @ W).reshape(-1)/sigma
    mean = torch.cholesky_solve(rhs[:, None], LH)[:, 0]
    inverse_within = torch.cholesky_solve(within.T, LSigma).T
    quadratic = ((within*inverse_within).sum()
                 +(n*k0/(n+k0))*xbar.square().sum())
    logdet_half = d/2*math.log1p(n/k0)+(n-1)*torch.log(torch.diagonal(LSigma)).sum()
    ll = -n*d/2*(math.log(2*math.pi)+ls)-logdet_half-quadratic/(2*sigma.square())
    if not bool(torch.isfinite(ll)) or not bool(torch.all(torch.isfinite(mean))):
        raise FloatingPointError('Nonfinite Gaussian content posterior')
    return ll, mean, H


def quadratic_moments_torch(mean, covariance, a, B, c=0.):
    """Exact mean/variance of c+a'r+0.5*r'Br for Gaussian r.

    B must be symmetric.  Leading batch dimensions follow torch broadcasting;
    singular positive-semidefinite covariance matrices are also permitted.
    """
    m, S, a, B, c = map(_t, (mean, covariance, a, B, c))
    if B.shape[-2:] != S.shape[-2:] or m.shape[-1] != S.shape[-1] or a.shape[-1] != m.shape[-1]:
        raise ValueError('Inconsistent quadratic-moment shapes')
    if not torch.allclose(B.detach(), B.detach().transpose(-1, -2), atol=1e-10, rtol=1e-10):
        raise ValueError('Quadratic coefficient must be symmetric')
    Bm = (B @ m.unsqueeze(-1)).squeeze(-1)
    value = c+(a*m).sum(-1)+.5*(m*Bm).sum(-1)+.5*(B*S.transpose(-1, -2)).sum((-1, -2))
    linear = a+Bm
    BS = B @ S
    variance = (linear*(S @ linear.unsqueeze(-1)).squeeze(-1)).sum(-1)
    variance = variance+.5*(BS*BS.transpose(-1, -2)).sum((-1, -2))
    return value, variance


def _bilinear_moments(source, target, Csource, Ccross, Ctarget, u, v, M, alpha):
    """Moments of alpha+u'a+v'b+a'Mb using only a 2q marginal."""
    batch = target.shape[:-1]
    source = source.expand(*batch, source.shape[-1])
    Cs = Csource.expand(*batch, *Csource.shape[-2:])
    mean = torch.cat((source, target), -1)
    covariance = torch.cat((torch.cat((Cs, Ccross), -1),
                            torch.cat((Ccross.transpose(-1, -2), Ctarget), -1)), -2)
    zero = torch.zeros_like(M)
    B = torch.cat((torch.cat((zero, M), -1), torch.cat((M.T, zero), -1)), -2)
    return quadratic_moments_torch(mean, covariance, torch.cat((u, v)), B, alpha)


def graph_bound_torch(mean, covariance, bw_mem, Btot, internal_counts,
                      dout, u, v, M, alpha):
    """Curvature lower bound for FK log likelihood / fixed background.

    Internal logits are log(b_j)+alpha+u'r_i+v'r_j+r_i'Mr_j.  One external
    bucket has constant logit log(Btot-sum(bw_mem)) when its mass is positive.
    Self targets are excluded.  dout is TOTAL source out-degree; internal_counts
    is a source-by-target count matrix.  No separate likelihood is added for
    the bucket: the fixed per-target background factors cancel in this ratio.

    The curvature correction is 1/4 tr(P Cov(logits)), P=I-11'/K.  We compute
    it as the sum of variances of centered logits.  This is identical to
    sum(Var(logit))-Var(sum(logit))/K, but avoids cancellation of a large random
    source-common shift.  Each variance uses at most a 2q Gaussian marginal.
    """
    mean, covariance = _t(mean), _t(covariance)
    bw, counts, degrees = _t(bw_mem), _t(internal_counts), _t(dout)
    u, v, M, alpha = map(_t, (u, v, M, alpha))
    n, q = len(bw), u.numel()
    zero = mean.sum()*0+covariance.sum()*0+u.sum()*0+v.sum()*0+M.sum()*0+alpha*0
    if n == 1 or not bool(torch.any(degrees > 0)):
        return zero
    outside_mass = float(Btot)-float(bw.detach().sum())
    if outside_mass < -1e-9:
        raise ValueError('Total background weight is smaller than module weight')
    outside_mass = max(0., outside_mass)
    has_outside = int(outside_mass > 0.)
    K = n-1+has_outside
    if K == 1:
        # The sole legal target has probability one, under both models.
        return zero
    if mean.shape != (n*q,) or covariance.shape != (n*q, n*q):
        raise ValueError('Role moments must have iid table-role coordinates')
    R = mean.reshape(n, q)
    C = covariance.reshape(n, q, n, q).permute(0, 2, 1, 3)
    index = torch.arange(n, device=R.device)
    diag_C = C[index, index]
    row_sum = C.sum(1)
    all_cov = row_sum.sum(0)
    all_mean = R.sum(0)
    total = zero
    for i in range(n):
        if not bool(degrees[i] > 0):
            continue
        base_mass = float(Btot)-bw[i]
        if not bool(base_mass > 0):
            raise ValueError('Observed source has no eligible target')
        js = index[index != i]
        source, source_cov = R[i], C[i, i]
        cross = C[i, js]
        target, target_cov = R[js], diag_C[js]
        inside_mean, _ = _bilinear_moments(source, target, source_cov, cross,
                                          target_cov, u, v, M, alpha)
        choices = torch.log(bw[js])+inside_mean
        if has_outside:
            choices = torch.cat((choices, choices.new_tensor([math.log(outside_mass)])))

        # For every internal logit subtract 1/K times the sum of internal
        # logits.  The external logit's stochastic contribution is zero.
        other_mean = all_mean-source
        source_other = row_sum[i]-source_cov
        other_cov = all_cov-row_sum[i]-row_sum[i].T+source_cov
        target_other = row_sum[js]-C[js, i]
        centered_mean = target-other_mean/K
        centered_cross = cross-source_other[None]/K
        centered_cov = (target_cov-(target_other+target_other.transpose(-1, -2))/K
                        +other_cov[None]/(K*K))
        _, centered_var = _bilinear_moments(
            source, centered_mean, source_cov, centered_cross, centered_cov,
            u*(has_outside/K), v, M, alpha*0.)
        correction = centered_var.sum()
        if has_outside:
            _, sum_var = _bilinear_moments(
                source, other_mean, source_cov, source_other, other_cov,
                u*(n-1), v, M, alpha*0.)
            correction = correction+sum_var/(K*K)
        # Rounding can cause a tiny negative variance; reject a material one.
        scale = 1.+float(centered_var.detach().abs().sum())
        if float(correction.detach()) < -1e-9*scale:
            raise FloatingPointError('Negative logit covariance correction')
        correction = torch.clamp_min(correction, 0.)
        total = total+(counts[i, js]*inside_mean).sum()
        total = total-degrees[i]*(torch.logsumexp(choices, 0)+.25*correction-torch.log(base_mass))
    return total


def _validate(Xm, bw_mem, Btot, internal_counts, dout, W, u, v, M, alpha, log_s2, k0):
    X, bw, ct, do, W, u, v, M = map(lambda a: np.asarray(a, dtype=float),
                                    (Xm, bw_mem, internal_counts, dout, W, u, v, M))
    if X.ndim != 2 or len(X) < 1 or W.ndim != 2 or W.shape[0] != X.shape[1]:
        raise ValueError('Inconsistent content/loading shapes')
    n, q = len(X), W.shape[1]
    if q < 1 or q > W.shape[0] or u.shape != (q,) or v.shape != (q,) or M.shape != (q, q):
        raise ValueError('Inconsistent role rule shapes')
    if bw.shape != (n,) or ct.shape != (n, n) or do.shape != (n,):
        raise ValueError('Inconsistent graph shapes')
    if any(not np.all(np.isfinite(a)) for a in (X, bw, ct, do, W, u, v, M)):
        raise ValueError('Nonfinite input')
    if not all(np.isfinite(float(a)) for a in (Btot, alpha, log_s2, k0)) or k0 <= 0:
        raise ValueError('Invalid scalar parameter')
    if np.any(bw <= 0) or np.any(ct < 0) or np.any(do < 0) or np.any(np.diag(ct) != 0):
        raise ValueError('Invalid background/counts or nonzero self-reference')
    if np.any(ct.sum(1) > do+1e-8) or Btot < bw.sum()-1e-9:
        raise ValueError('Internal observations/background weight exceed total')
    if Btot <= bw.sum() and np.any(do-ct.sum(1) > 1e-8):
        raise ValueError('External observations without external target weight')
    if np.any((Btot-bw <= 0) & (do > 0)):
        raise ValueError('Observed source has no eligible target')
    return X, bw, ct, do, W, u, v, M


# Algebraically identical batched implementation. The original loop remains
# above as an independent comparison reference; only this alias is scored.
from graph_vectorized import graph_bound_torch as _unprojected_graph_bound_torch


def project_roles_torch(mean, covariance, n):
    """Return moments of (P_C⊗I_q)r; do NOT apply role amplitudes here.

    Block centering is equivalent to left/right multiplication by P_C⊗I_q.
    It uses O(n²q²) arithmetic and permits a singular returned covariance.
    """
    m, V = _t(mean), _t(covariance)
    if int(n) != n or n < 1 or m.ndim != 1 or m.numel() % n:
        raise ValueError('Invalid raw-role mean or table count')
    n = int(n)
    q = m.numel()//n
    if q < 1 or V.shape != (n*q, n*q):
        raise ValueError('Invalid raw-role covariance shape')
    rows = m.reshape(n, q)
    projected_mean = (rows-rows.mean(0, keepdim=True)).reshape(-1)
    blocks = V.reshape(n, q, n, q)
    centered = (blocks-blocks.mean(0, keepdim=True)
                -blocks.mean(2, keepdim=True)+blocks.mean((0, 2), keepdim=True))
    projected_covariance = centered.reshape(n*q, n*q)
    return projected_mean, .5*(projected_covariance+projected_covariance.T)


def graph_bound_torch(mean, covariance, bw_mem, Btot, internal_counts, dout,
                      u, v, M, alpha):
    """Unchanged target-choice graph bound evaluated at projected raw roles.

    u/v/M already include amplitudes from the outer coupled model. Applying
    D again here would incorrectly rescale the likelihood.
    """
    projected_mean, projected_covariance = project_roles_torch(mean, covariance, len(bw_mem))
    return _unprojected_graph_bound_torch(projected_mean, projected_covariance,
        bw_mem, Btot, internal_counts, dout, u, v, M, alpha)



def evaluate_module(state, Xm, bw_mem, Btot, internal_counts, dout,
                    W, u, v, M, alpha, log_s2, k0=5.):
    """Differentiable bound with the local variational state held fixed.

    The envelope interpretation requires a stationary local solution.  The
    caller must inspect solve_module's convergence flag before using it.
    """
    ll, m0, H = content_posterior_torch(Xm, W, log_s2, k0)
    m, V = _t(state['mean']).detach(), _t(state['covariance']).detach()
    if m.shape != m0.shape or V.shape != H.shape:
        raise ValueError('Local state does not match module size')
    LH, LV = torch.linalg.cholesky(H), torch.linalg.cholesky(V)
    dm = m-m0
    kl = .5*((H*V.T).sum()+dm @ H @ dm-len(m)
              -2*torch.log(torch.diagonal(LH)).sum()-2*torch.log(torch.diagonal(LV)).sum())
    graph = graph_bound_torch(m, V, bw_mem, Btot, internal_counts, dout, u, v, M, alpha)
    return ll-kl+graph


def solve_module(Xm, bw_mem, Btot, internal_counts, dout, W, u, v, M, alpha,
                 log_s2, k0=5., initial=None, maxiter=200, tol=1e-8):
    """Optimize full-covariance Gaussian roles from the content posterior.

    A non-None initial state is rejected: this prototype deliberately uses one
    deterministic initialization for every candidate.  Posterior-whitened
    Cholesky coordinates enforce positive covariance.  Numerical box limits on
    Cholesky log diagonals are diagnostics, not accepted model constraints.
    """
    if initial is not None:
        raise ValueError('Warm initialization is disabled in the anchored protocol')
    if int(maxiter) != maxiter or maxiter < 1 or not math.isfinite(tol) or tol <= 0:
        raise ValueError('maxiter must be positive integer; tol must be positive')
    X, bw, ct, do, W, u, v, M = _validate(
        Xm, bw_mem, Btot, internal_counts, dout, W, u, v, M, alpha, log_s2, k0)
    ll, m0t, Ht = content_posterior_torch(X, W, log_s2, k0)
    m0, H = m0t.detach().numpy(), Ht.detach().numpy()
    dim = len(m0)
    LH = np.linalg.cholesky(H)
    C0 = np.linalg.solve(LH.T, np.eye(dim))
    V0 = C0 @ C0.T
    outside = max(0., float(Btot)-float(bw.sum()))
    graph_constant = ((not np.any(u) and not np.any(v) and not np.any(M))
                      or not np.any(do) or len(X) == 1 or (len(X) == 2 and outside == 0.))
    stationary_tol = 10*tol
    metadata = dict(stationarity_tol=stationary_tol,
                    gradient_coordinates='content-posterior-whitened mean and log-Cholesky',
                    warm_start_used=False, bound_kind='Gaussian ELBO with LSE curvature lower bound')
    if graph_constant:
        g = float(graph_bound_torch(m0, V0, bw, Btot, ct, do, u, v, M, alpha))
        return dict(mean=m0, covariance=V0, chol=np.linalg.cholesky(V0),
                    bound=float(ll)+g, content=float(ll), kl=0., graph=g,
                    converged=True, grad_inf=0., iterations=0,
                    optimizer_success=True, optimizer_status=0,
                    cholesky_bound_hit=False, message='Role-independent graph: exact content posterior',
                    **metadata)
    tr, tc = np.tril_indices(dim)
    diag_mask = tr == tc
    trt, tct = torch.as_tensor(tr), torch.as_tensor(tc)
    dmask = torch.as_tensor(diag_mask)
    C0t = _t(C0)

    def unpack(x):
        entries = torch.where(dmask, torch.exp(x[dim:]), x[dim:])
        L = torch.zeros((dim, dim), dtype=x.dtype, device=x.device)
        L = L.index_put((trt, tct), entries)
        return x[:dim], L

    def components(x):
        a, L = unpack(x)
        mean = m0t+C0t @ a
        root = C0t @ L
        V = root @ root.T
        kl = .5*(a.square().sum()+L.square().sum()-dim-2*x[dim:][dmask].sum())
        graph = graph_bound_torch(mean, V, bw, Btot, ct, do, u, v, M, alpha)
        return mean, V, kl, graph

    def fun(x):
        xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        _, _, kl, graph = components(xt)
        loss = kl-graph
        grad = torch.autograd.grad(loss, xt)[0]
        value, gradient = float(loss.detach()), grad.detach().numpy()
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError('Nonfinite local variational objective/gradient')
        return value, gradient

    x0 = np.zeros(dim+len(tr))
    bounds = [(None, None)]*dim+[(-14., 14.) if b else (None, None) for b in diag_mask]
    result = minimize(fun, x0, jac=True, method='L-BFGS-B', bounds=bounds,
                      options=dict(maxiter=int(maxiter), maxls=40, gtol=tol,
                                   ftol=1e-14, maxcor=20))
    loss, grad = fun(result.x)
    total_iter = int(result.nit)
    # A function-tolerance stop need not be stationary.  A deterministic retry
    # consumes the remaining original budget rather than doubling it.
    if np.max(np.abs(grad)) > stationary_tol and total_iter < maxiter:
        retry = minimize(fun, result.x, jac=True, method='L-BFGS-B', bounds=bounds,
                         options=dict(maxiter=int(maxiter-total_iter), maxls=50,
                                      gtol=tol, ftol=1e-15, maxcor=30))
        retry_loss, retry_grad = fun(retry.x)
        total_iter += int(retry.nit)
        if retry_loss <= loss:
            result, loss, grad = retry, retry_loss, retry_grad
    with torch.no_grad():
        mean, covariance, kl, graph = components(_t(result.x))
    ld = result.x[dim:][diag_mask]
    on_bound = bool(np.any(np.abs(ld) >= 14.-1e-7))
    gi = float(np.max(np.abs(grad)))
    converged = bool(np.isfinite(loss) and gi <= stationary_tol and not on_bound)
    cov = covariance.numpy()
    return dict(mean=mean.numpy(), covariance=cov, chol=np.linalg.cholesky(cov),
                bound=float(ll-kl+graph), content=float(ll), kl=float(kl), graph=float(graph),
                converged=converged, grad_inf=gi, iterations=total_iter,
                optimizer_success=bool(result.success), optimizer_status=int(result.status),
                cholesky_bound_hit=on_bound, message=str(result.message), **metadata)
