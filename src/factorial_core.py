"""Source-only solver with a tighter binary-lognormal curvature bound.

The likelihood model, full Gaussian family and initialization are unchanged.
The curvature coefficient is reduced to 1/8 after exact target aggregation.
This changes the approximation objective; it is not an equivalent-compute patch.  Only t_i = u' (P_C r)_i participates in the graph
factor.  Optimize its n zero-sum coordinates; integrate/reconstruct all other
directions analytically.  Dense posterior matrices are materialized solely for
compatibility with the existing evaluator and final archive.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from relative_core import _validate


def _content(X, W, log_s2, k0):
    n, d = X.shape
    q = W.shape[1]
    G = np.eye(q) + W.T @ W
    factor = cho_factor(G, lower=True, check_finite=True)
    Gi = cho_solve(factor, np.eye(q))
    Gi = .5 * (Gi + Gi.T)
    sigma = math.exp(log_s2 / 2.)
    if not math.isfinite(sigma) or sigma <= 0:
        raise FloatingPointError('Noise scale underflow/overflow')
    xbar = X.mean(0)
    centered = X - xbar
    Y = centered @ W
    m0 = (Y @ Gi) / sigma
    # Centering only removes floating-point residue in an algebraically zero
    # common mode.  The unchanged common raw-role prior is retained in V0.
    m0 -= m0.mean(0, keepdims=True)
    quad = (float(np.sum(centered * centered)) - float(np.sum((Y @ Gi) * Y))
            + n * k0 / (n + k0) * float(xbar @ xbar))
    logdetG = float(2 * np.log(np.diag(factor[0])).sum())
    ll = (-n*d/2. * (math.log(2*math.pi) + log_s2)
          -d/2. * math.log1p(n/k0) -(n-1)/2. * logdetG
          -quad/(2*sigma*sigma))
    if not math.isfinite(ll) or not np.isfinite(m0).all():
        raise FloatingPointError('Nonfinite Gaussian content posterior')
    return ll, m0, G, Gi


def _covariance_residual(V, W, u, gamma, G, variance):
    """Conservative bound on the parent's whitened log-Cholesky gradient.

    E=H V-I is formed using block/rank-one actions, not a dense H@V product.
    In the parent's Cholesky whitening, ||grad_L||_inf is bounded by
    sqrt(cond(H0))*||E||_F*sqrt(lambda_max(K_white)).  H0 has common-mode
    eigenvalue 1 and contrast eigenvalues of G; K_white <= 1+variance*max(gamma).
    Diagonal log-Cholesky coordinates multiply by L_ii <= 1 at the analytic
    covariance optimum.  A rounding allowance protects that final bound.
    """
    n = len(gamma)
    q = len(u)
    blocks = V.reshape(n, q, n, q)
    centered = blocks - blocks.mean(0, keepdims=True)
    action = blocks + np.einsum('ab,ibjc->iajc', W.T @ W, centered)
    source = np.einsum('a,iajb->ijb', u, blocks)
    source -= source.mean(0, keepdims=True)
    source *= gamma[:, None, None]
    source -= source.mean(0, keepdims=True)
    action += np.einsum('a,ijb->iajb', u, source)
    residual = action.reshape(n*q, n*q) - np.eye(n*q)
    raw = float(np.linalg.norm(residual, 'fro'))
    factor = math.sqrt(float(np.linalg.eigvalsh(G)[-1]))
    factor *= math.sqrt(1. + variance * float(np.max(gamma, initial=0.)))
    return raw, factor * raw * (1. + 64*np.finfo(float).eps)


def solve_module(Xm, bw_mem, Btot, internal_counts, dout, W, u, v, M,
                 alpha, log_s2, k0=5., initial=None, maxiter=200, tol=1e-8):
    """Full-Gaussian optimum of the tighter source-only curvature bound.

    The mean-gradient stopping value is a conservative upper bound on the
    original content-whitened infinity norm, not a relaxed replacement.  A
    two-norm is invariant to the change between Cholesky and analytic
    whitenings and upper-bounds the original infinity norm.  The original
    accepted 1e-5 gate can therefore be applied unchanged by the caller.
    """
    if initial is not None:
        raise ValueError('Warm initialization remains disabled')
    if int(maxiter) != maxiter or maxiter < 1 or not math.isfinite(tol) or tol <= 0:
        raise ValueError('Invalid iteration budget or tolerance')
    X, bw, counts, degrees, W, u, v, M = _validate(
        Xm, bw_mem, Btot, internal_counts, dout, W, u, v, M,
        alpha, log_s2, k0)
    if np.any(M != 0) or np.any(v != 0) :
        raise ValueError('Source-only specialization requires M=v exactly zero')
    n, d = X.shape
    q = W.shape[1]
    N = n*q
    P = np.eye(n) - np.ones((n, n))/n
    Q = np.ones((n, n))/n
    ll, m0, G, Gi = _content(X, W, float(log_s2), float(k0))
    V0 = np.kron(Q, np.eye(q)) + np.kron(P, Gi)
    outside = max(0., float(Btot)-float(bw.sum()))
    g = Gi @ u
    variance = float(u @ g)
    if not math.isfinite(variance) or variance < 0:
        raise FloatingPointError('Invalid scalar role variance')
    constant = n == 1 or outside == 0. or not np.any(degrees) or variance == 0.
    gamma = np.zeros(n) if constant else .25 * degrees
    iterations, backtracks = 0, 0
    success = True
    message = 'Role-independent graph: exact content posterior'
    mean_bound = 0.
    eta = np.zeros(n)

    if constant:
        mean, cov = m0.reshape(-1), V0
        graph, kl, logdet_precision = 0., 0., 0.
        if n > 1 and outside > 0 and np.any(degrees):
            inside = float(bw.sum()) - bw
            ld = np.logaddexp(np.log(inside)+float(alpha), math.log(outside))
            graph = float(np.sum(counts.sum(1)*float(alpha)-degrees*(ld-np.log(float(Btot)-bw))))
        collapsed = ll+graph
    else:
        root_variance = math.sqrt(variance)
        t0 = m0 @ u
        t0 -= t0.mean()
        inside = float(bw.sum()) - bw
        if np.any(inside <= 0):
            raise FloatingPointError('Nonpositive internal target weight')
        log_inside = np.log(inside)
        log_outside = math.log(outside)
        log_base = np.log(float(Btot)-bw)
        observed = counts.sum(1)

        def loss(at, hessian=False):
            t = float(alpha) + t0 + root_variance*at
            ld = np.logaddexp(log_inside+t, log_outside)
            probability = np.exp(log_inside+t-ld)
            value = (.5*float(at @ at)
                     +float(np.sum(degrees*(ld-log_base)-observed*t)))
            gradient = at+root_variance*(degrees*probability-observed)
            gradient -= gradient.mean()
            diagonal = (1.+variance*degrees*probability*(1.-probability)
                        if hessian else None)
            return value, gradient, diagonal

        success = False
        message = 'Iteration budget reached'
        for step in range(int(maxiter)+1):
            value, grad, diagonal = loss(eta, True)
            if not math.isfinite(value) or not np.isfinite(grad).all():
                raise FloatingPointError('Nonfinite scalar mean objective')
            # The map from zero-sum eta to original whitened roles is an
            # isometry; this is >= the old coordinate-wise stopping residual.
            mean_bound = float(np.linalg.norm(grad))
            if mean_bound <= tol:
                success = True
                message = 'Unique source-only mean optimum reached'
                break
            if step == maxiter:
                break
            reciprocal = 1./diagonal
            multiplier = float(np.sum(reciprocal*grad)/reciprocal.sum())
            direction = reciprocal*(multiplier-grad)
            direction -= direction.mean()
            directional = float(grad @ direction)
            if not math.isfinite(directional) or directional >= 0:
                raise FloatingPointError('Non-descent constrained Newton step')
            rate, accepted = 1., False
            for line in range(31):
                proposal = eta+rate*direction
                proposal -= proposal.mean()
                trial, _, _ = loss(proposal)
                rounding = 32*np.finfo(float).eps*max(1., abs(value), abs(trial))
                if math.isfinite(trial) and trial <= value+1e-4*rate*directional+rounding:
                    eta = proposal
                    iterations += 1
                    backtracks += line
                    accepted = True
                    break
                rate *= .5
            if not accepted:
                message = 'Newton line search did not produce a finite decrease'
                break

        value, grad, _ = loss(eta)
        mean_bound = float(np.linalg.norm(grad))
        precision_diagonal = 1.+variance*gamma
        weights = 1./precision_diagonal
        covariance_t_normalized = np.diag(weights)-np.outer(weights, weights)/weights.sum()
        # Its null common mode is retained separately in V0, not discarded.
        normalized_loading = g/root_variance
        mean = (m0+eta[:, None]*normalized_loading).reshape(-1)
        cov = V0+np.kron(covariance_t_normalized-P,
                        np.outer(normalized_loading, normalized_loading))
        logdet_precision = float(np.log(precision_diagonal).sum()
                                 +math.log(float(weights.mean())))
        trace_delta = float(np.trace(covariance_t_normalized))-(n-1)
        kl = .5*(float(eta @ eta)+trace_delta+logdet_precision)
        t = float(alpha)+t0+root_variance*eta
        ld = np.logaddexp(log_inside+t, log_outside)
        variance_t = variance*np.diag(covariance_t_normalized)
        graph = float(np.sum(observed*t-degrees*(ld-log_base)-.5*gamma*variance_t))
        collapsed = ll-value-.5*logdet_precision

    cov = .5*(cov+cov.T)
    if not np.isfinite(mean).all() or not np.isfinite(cov).all():
        raise FloatingPointError('Nonfinite reconstructed posterior')
    chol = np.linalg.cholesky(cov)
    raw_cov_residual, covariance_bound = _covariance_residual(
        cov, W, u, gamma, G, variance)
    gi = max(mean_bound, covariance_bound)
    # Original whitened covariance eigenvalues lie in [1/(1+v0 max gamma),1].
    # This normally proves the old log-Cholesky box cannot be hit.  Fall back
    # to its actual coordinates only if that proof is insufficient.
    log_scale_bound = .5*math.log1p(variance*float(np.max(gamma, initial=0.)))
    on_bound = False
    if log_scale_bound >= 14.-1e-7:
        H0 = np.eye(N)+np.kron(P, W.T @ W)
        L0 = np.linalg.cholesky(H0)
        Vwhite = L0.T @ cov @ L0
        Lwhite = np.linalg.cholesky(.5*(Vwhite+Vwhite.T))
        on_bound = bool(np.any(np.abs(np.log(np.diag(Lwhite))) >= 14.-1e-7))
    common_mean = mean.reshape(n, q).mean(0)
    blocks = cov.reshape(n, q, n, q)
    common = max(float(np.max(np.abs(common_mean), initial=0.)),
                 float(np.max(np.abs(blocks.mean(0)-np.eye(q)[:, None, :]/n), initial=0.)))
    if common > 1e-8:
        raise FloatingPointError('Unused common raw mode departed from its exact prior')
    bound = ll-kl+graph
    error = abs(bound-collapsed)
    if not math.isfinite(bound) or error > 1e-8*max(1., abs(bound)):
        raise FloatingPointError('Source-only collapsed and reconstructed scores disagree')
    return dict(mean=mean, covariance=cov, chol=chol, bound=bound, content=ll,
                kl=kl, graph=graph, converged=bool(gi <= 10*tol and not on_bound),
                grad_inf=gi, iterations=iterations, optimizer_success=bool(success),
                optimizer_status=0 if success else 1, cholesky_bound_hit=on_bound,
                message=message, stationarity_tol=10*tol,
                gradient_coordinates='conservative upper bounds on original content-posterior-whitened mean and log-Cholesky gradients',
                warm_start_used=False, bound_kind='Gaussian ELBO with source-only binary LSE global curvature lower bound',
                solver='exact source-only covariance plus zero-sum scalar Newton mean',
                raw_common_mode_residual=common,
                analytic_covariance_grad_inf=covariance_bound,
                covariance_precision_residual_fro=raw_cov_residual,
                whitened_mean_gradient_upper_bound=mean_bound,
                collapsed_score_error=error, newton_backtracks=backtracks)
