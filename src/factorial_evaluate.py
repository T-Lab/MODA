"""Fixed-Gaussian tighter ELBO for source-only, coefficient 1/8."""
import math
import numpy as np
import torch


def evaluate_module(state, Xm, bw_mem, Btot, internal_counts, dout,
                    W, u, v, M, alpha, log_s2, k0=5.):
    def t(x):
        return x.to(dtype=torch.float64) if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.float64)
    W,u,v,M,alpha,ls=map(t,(W,u,v,M,alpha,log_s2))
    if bool(torch.any(v.detach()!=0)) or bool(torch.any(M.detach()!=0)):
        raise ValueError('source_only restriction required')
    X=t(Xm);n,d=X.shape;q=W.shape[1]
    m=t(state['mean']).detach().reshape(n,q)
    V=t(state['covariance']).detach()
    blocks=V.reshape(n,q,n,q)
    projected=(blocks-blocks.mean(0,keepdim=True)-blocks.mean(2,keepdim=True)
               +blocks.mean((0,2),keepdim=True))
    ix=torch.arange(n)
    diagonal=projected[ix,:,ix,:]
    pm=m-m.mean(0,keepdim=True)
    within=X-X.mean(0,keepdim=True)
    sigma=torch.exp(ls/2)
    residual=within-sigma*(pm@W.T)
    quadratic=residual.square().sum()+sigma.square()*((W.T@W)*diagonal.sum(0)).sum()
    quadratic=quadratic+(n*k0/(n+k0))*X.mean(0).square().sum()
    likelihood=-n*d/2*(math.log(2*math.pi)+ls)-d/2*math.log1p(n/k0)-quadratic/(2*sigma.square())
    # q is held fixed when taking these derivatives. Cache only its entropy.
    if '_prior_kl' not in state:
        chol=np.asarray(state['chol'])
        state['_prior_kl']=float(.5*(np.trace(np.asarray(state['covariance']))
            +np.asarray(state['mean'])@np.asarray(state['mean'])-n*q
            -2*np.log(np.diag(chol)).sum()))
    graph=u.sum()*0
    outside=max(0.,float(Btot)-float(np.asarray(bw_mem).sum()))
    if n>1 and outside>0:
        bw=t(bw_mem);degree=t(dout);ct=t(internal_counts)
        mean=pm@u+alpha
        variance=torch.einsum('a,iab,b->i',u,diagonal,u)
        inside=bw.sum()-bw
        ld=torch.logaddexp(torch.log(inside)+mean,mean.new_tensor(math.log(outside)))
        graph=(ct.sum(1)*mean-degree*(ld-torch.log(float(Btot)-bw)
                     +.125*variance)).sum()
    return likelihood-state['_prior_kl']+graph
