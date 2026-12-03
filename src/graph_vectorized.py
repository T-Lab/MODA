"""Vectorized equivalent of the frozen anchored FK curvature bound.

Development utility outside the active inference source.  This changes only
the batching of Gaussian moment calculations.  It does not change the target
set, outside-bucket convention, objective, prior, or posterior parameterization.
No Python loop over source tables is used.  Callers retain the frozen input
validation and verify numerical equivalence before adopting this implementation.
"""
from __future__ import annotations

import math
import torch


def _t(x):
    return x.to(dtype=torch.float64) if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.float64)


def _bilinear_moments(source, target, Csource, Ccross, Ctarget, u, v, M, alpha):
    """Broadcast Gaussian moments of alpha+u'a+v'b+a'Mb.

    The block identities below equal the full 2q-dimensional quadratic formula
    but avoid constructing its zero blocks.  Ccross = Cov(a,b), not Cov(b,a).
    """
    gi = u+target @ M.T
    gj = v+source @ M
    mean = (alpha+(source*u).sum(-1)+(target*v).sum(-1)
            +(source*(target @ M.T)).sum(-1)+(M*Ccross).sum((-1, -2)))
    linear_var = (gi*(Csource @ gi.unsqueeze(-1)).squeeze(-1)).sum(-1)
    linear_var = linear_var+2*(gi*(Ccross @ gj.unsqueeze(-1)).squeeze(-1)).sum(-1)
    linear_var = linear_var+(gj*(Ctarget @ gj.unsqueeze(-1)).squeeze(-1)).sum(-1)
    MCt = M @ Ccross.transpose(-1, -2)
    quadratic_var = ((M @ Ctarget @ M.T)*Csource.transpose(-1, -2)).sum((-1, -2))
    quadratic_var = quadratic_var+(MCt*MCt.transpose(-1, -2)).sum((-1, -2))
    return mean, linear_var+quadratic_var


def graph_bound_torch(mean, covariance, bw_mem, Btot, internal_counts,
                      dout, u, v, M, alpha):
    """Same signature and mathematical bound as frozen anchored_core.

    n-by-n moment batches include self entries for efficient broadcasting; those
    entries are masked out of the likelihood and covariance correction.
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
        return zero
    if mean.shape != (n*q,) or covariance.shape != (n*q, n*q):
        raise ValueError('Role moments must have iid table-role coordinates')
    base_mass = float(Btot)-bw
    if bool(torch.any(base_mass[degrees > 0] <= 0)):
        raise ValueError('Observed source has no eligible target')
    R = mean.reshape(n, q)
    C = covariance.reshape(n, q, n, q).permute(0, 2, 1, 3)
    index = torch.arange(n, device=R.device)
    self_mask = torch.eye(n, dtype=torch.bool, device=R.device)
    diag_C = C[index, index]
    row_sum = C.sum(1)
    all_cov = row_sum.sum(0)
    other_mean = R.sum(0)[None]-R
    source_other = row_sum-diag_C
    other_cov = all_cov[None]-row_sum-row_sum.transpose(-1, -2)+diag_C

    # i indexes the source axis; j indexes the target axis.
    source, target = R[:, None], R[None, :]
    source_cov, target_cov = diag_C[:, None], diag_C[None, :]
    inside_mean, _ = _bilinear_moments(source, target, source_cov, C,
                                      target_cov, u, v, M, alpha)
    choices = (torch.log(bw)[None]+inside_mean).masked_fill(self_mask, -torch.inf)
    if has_outside:
        choices = torch.cat((choices, choices.new_full((n, 1), math.log(outside_mass))), dim=1)

    # Center every internal logit by the average of all K eligible logits.
    target_other = row_sum[None]-C.transpose(0, 1)
    centered_mean = target-other_mean[:, None]/K
    centered_cross = C-source_other[:, None]/K
    centered_cov = (target_cov-(target_other+target_other.transpose(-1, -2))/K
                    +other_cov[:, None]/(K*K))
    _, centered_var = _bilinear_moments(
        source, centered_mean, source_cov, centered_cross, centered_cov,
        u*(has_outside/K), v, M, alpha*0.)
    centered_var = centered_var.masked_fill(self_mask, 0.)
    correction = centered_var.sum(1)
    if has_outside:
        _, sum_var = _bilinear_moments(
            R, other_mean, diag_C, source_other, other_cov,
            u*(n-1), v, M, alpha*0.)
        correction = correction+sum_var/(K*K)
    scales = 1.+centered_var.detach().abs().sum(1)
    # The frozen implementation evaluates only sources with observed edges.
    active = degrees > 0
    if bool(torch.any((correction.detach() < -1e-9*scales) & active)):
        raise FloatingPointError('Negative logit covariance correction')
    correction = torch.clamp_min(correction, 0.)
    numerator = (counts*inside_mean).masked_fill(self_mask, 0.).sum(1)
    return (numerator[active]-degrees[active]*(torch.logsumexp(choices[active], 1)
             +.25*correction[active]-torch.log(base_mass[active]))).sum()+zero
