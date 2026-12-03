"""Context-conditioned table roles.  Content model per module C (n tables):
  X_C = 1 mu^T + R W^T + E,  mu ~ N(0, s2/k0 I),  E_ij ~ N(0, s2),  s2 ~ IG(a0, b0) shared by the whole database.
  Roles sum to zero within a module: R = U S (U: Helmert basis of 1-perp).  Role prior (normalised Gaussian):
  p(S) prop. to exp{-(|S|^2 + lam * sum_i |r_i - T mean_{j in N_i} r_j - t|^2) / (2 s2)},  N_i = module-internal FK targets of i.
  Mu, S and s2 are integrated; theta = (W, T, t, lam) point-estimated with priors W,T ~ N(0,1), t ~ N(0,I), lam ~ Exp(1).
J(Z, theta) = log p(X | Z, theta) + log p(theta)   (uniform partition prior, as in the current model; constants dropped)."""
import heapq, math, time
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
LAM_GRID = (0.1, 0.3, 1., 3.)


def helmert(n):
    U = np.zeros((n, n - 1))
    for k in range(1, n):
        U[:k, k - 1] = 1.; U[k, k - 1] = -k; U[:, k - 1] /= math.sqrt(k*(k + 1))
    return U


class Theta:
    def __init__(self, d, q, W=None, T=None, t=None, lam=0., A=None, alpha=0.):
        self.W = np.zeros((d, q)) if W is None else np.ascontiguousarray(W, float)
        self.T = np.zeros((q, q)) if T is None else np.ascontiguousarray(T, float)
        self.t = np.zeros(q) if t is None else np.ascontiguousarray(t, float)
        self.lam = float(lam); self.A = np.zeros((q, 2)) if A is None else np.ascontiguousarray(A, float); self.alpha = float(alpha)

    def copy(self): return Theta(*self.W.shape, self.W.copy(), self.T.copy(), self.t.copy(), self.lam, self.A.copy(), self.alpha)
    def logprior(self, wvar=1., lmean=1.):
        return -.5*(self.W**2).sum()/wvar - .5*(self.T**2).sum() - .5*(self.t**2).sum() - self.lam/lmean - .5*(self.A**2).sum() - .5*self.alpha**2
    def wzero(self): return not np.any(self.W)


def module_terms(Xm, N, W, T, t, lam, k0, U=None, A=None, F=None):
    """(phi, ld) of one module.  Xm: n x d tensor; N: list of internal target index lists (module-local);
    W (d x q), T (q x q), t (q,) tensors; lam float or 0-d tensor.  phi enters the shared s2 sum, ld the log-determinants."""
    n, d = Xm.shape; xb = Xm.mean(0)
    phi = n*(xb @ xb)/(1 + n/k0); ld = d/2*math.log1p(n/k0)
    if n == 1: return phi, ld
    U = torch.as_tensor(helmert(n) if U is None else U); Y = U.T @ Xm; q = W.shape[1]; m = n - 1
    phi = phi + (Y*Y).sum()
    wz = not bool(torch.any(W != 0)); has = any(N)
    if wz: return phi, ld                                    # W = 0: content score independent of T, t, lam (C24 suppl. 6)
    Iq = torch.eye(q); GtG = torch.kron(torch.eye(m), W.T @ W); Gty = (Y @ W).reshape(-1)
    lam_on = has and float(lam.detach() if torch.is_tensor(lam) else lam) > 0
    if lam_on:
        P = torch.zeros(n, n); dv = torch.zeros(n)
        for i, Ni in enumerate(N):
            if Ni: dv[i] = 1.; P[i, Ni] = 1./len(Ni)
        Bt = (torch.kron(torch.diag(dv), Iq) - torch.kron(P, T)) @ torch.kron(U, Iq)
        c = torch.kron(dv, t) if A is None else (dv[:, None]*(t[None, :] + F @ A.T)).reshape(-1); Btc = Bt.T @ c
        Qt = torch.eye(m*q) + lam*(Bt.T @ Bt); LQ = torch.linalg.cholesky(Qt)
        v = torch.cholesky_solve(Btc[:, None], LQ)[:, 0]
        phi = phi + lam*lam*(Btc @ v); ld = ld - torch.log(torch.diagonal(LQ)).sum()
        b = lam*Btc + Gty; H = Qt + GtG
    else:
        b = Gty; H = torch.eye(m*q) + GtG
    LH = torch.linalg.cholesky(H)
    phi = phi - b @ torch.cholesky_solve(b[:, None], LH)[:, 0]
    ld = ld + torch.log(torch.diagonal(LH)).sum()
    return phi, ld


def role_posterior_mean(Xm, N, th, k0, F=None):
    """Posterior mean of roles R (n x q) in one module (R = U s)."""
    n = len(Xm); q = th.W.shape[1]
    if n == 1 or th.wzero(): return np.zeros((n, q))
    U = helmert(n); Y = U.T @ Xm; m = n - 1; W, T, t = th.W, th.T, th.t; Iq = np.eye(q)
    H = np.eye(m*q) + np.kron(np.eye(m), W.T @ W); b = (Y @ W).reshape(-1)
    if any(N) and th.lam > 0:
        P = np.zeros((n, n)); dv = np.zeros(n)
        for i, Ni in enumerate(N):
            if Ni: dv[i] = 1.; P[i, Ni] = 1./len(Ni)
        Bt = (np.kron(np.diag(dv), Iq) - np.kron(P, T)) @ np.kron(U, Iq)
        c = np.kron(dv, t) if F is None else (dv[:, None]*(t[None, :] + F @ th.A.T)).reshape(-1)
        H = H + th.lam*(Bt.T @ Bt); b = b + th.lam*(Bt.T @ c)
    return U @ np.linalg.solve(H, b).reshape(m, q)


class CtxRole:
    def __init__(self, X, edges, q=3, k0=5., a0=1., knn=5, upd='each', log=None, wvar=1., lmean=1., env=True, restart=False, envf=False, fk=False, norole=False):
        X = np.asarray(X, float); self.n, self.d = X.shape; self.R = X - X.mean(0)
        self.Rt = torch.as_tensor(self.R); self.k0 = k0; self.q = q; self.knn = knn; self.upd = upd
        self.wvar, self.lmean, self.env, self.restart = float(wvar), float(lmean), bool(env), bool(restart); self.envf, self.fk, self.norole = bool(envf), bool(fk), bool(norole)   # norole: W fixed at 0 (semantic model + fk)   # env=False: variant B, lam fixed at 0
        self.b0 = float(np.mean(self.R**2)); self.a = a0 + self.n*self.d/2
        self.out = [set() for _ in range(self.n)]; self.nb = [set() for _ in range(self.n)]
        for i, j in edges:
            if i != j: self.out[i].add(j); self.nb[i].add(j); self.nb[j].add(i)
        self.inn = [set() for _ in range(self.n)]
        for i, j in edges:
            if i != j: self.inn[j].add(i)
        self.bw = np.array([1. + len(self.inn[j]) for j in range(self.n)]); self.Btot = self.bw.sum()
        self.dout = np.array([len(o) for o in self.out], float)
        self.th = Theta(self.d, q); self.z = list(range(self.n)); self.members = {k: [k] for k in range(self.n)}
        self.next = self.n; self.log = log or (lambda s: None); self.stats = dict(theta_updates=0, theta_seconds=0., evals=0)
        self._recache()

    # ---------- scoring ----------
    def _N(self, mem):
        pos = {t: a for a, t in enumerate(mem)}
        return [sorted(pos[j] for j in self.out[i] if j in pos) for i in mem]

    def _F(self, mem):
        """V1 environment features of each member: share of its outgoing / incoming references inside the module,
        minus the share expected from background weights (b_j = 1 + in-degree) / out-degrees.  Module-dependent."""
        S = set(mem); F = np.zeros((len(mem), 2))
        bin_ = self.bw[mem].sum(); din = self.dout[mem].sum()
        for a_, i in enumerate(mem):
            if self.out[i]: F[a_, 0] = len(self.out[i] & S)/len(self.out[i]) - (bin_ - self.bw[i])/(self.Btot - self.bw[i])
            if self.inn[i]: F[a_, 1] = len(self.inn[i] & S)/len(self.inn[i]) - (din - self.dout[i])/max(self.dout.sum() - self.dout[i], 1.)
        return F

    def _fkstats(self, mem):
        """V2a: per source in the module, (# targets inside, out-degree, background mass inside / total)."""
        S = set(mem); bin_ = self.bw[mem].sum()
        return [(len(self.out[i] & S), self.dout[i], (bin_ - self.bw[i])/(self.Btot - self.bw[i])) for i in mem if self.out[i]]

    @staticmethod
    def _fkll(st, alpha):
        """log-lik of FK target choices, p(j|i) prop. b_j exp(alpha 1[j in module]), relative to alpha = 0 (singletons: 0)."""
        if torch.is_tensor(alpha): return sum(k*alpha - d*torch.log1p(torch.expm1(alpha)*w) for k, d, w in st) if st else torch.tensor(0.)
        return sum(k*alpha - d*math.log1p(math.expm1(alpha)*w) for k, d, w in st)

    def _mt(self, mem, N, W, T, t, lam, A, alpha):
        F = torch.as_tensor(self._F(mem)) if (self.envf and len(mem) > 1) else None
        p, l = module_terms(self.Rt[mem], N, W, T, t, lam, self.k0, A=A if F is not None else None, F=F)
        if self.fk and len(mem) > 1: l = l - self._fkll(self._fkstats(mem), alpha)     # enters J as -ld, so subtract
        return p, l

    def _terms(self, mem, th=None):
        th = th or self.th; self.stats['evals'] += 1
        with torch.no_grad():
            p, l = self._mt(mem, self._N(mem), torch.as_tensor(th.W), torch.as_tensor(th.T), torch.as_tensor(th.t), th.lam,
                            torch.as_tensor(th.A), th.alpha)
        return float(p), float(l)

    def _recache(self):
        self.cache = {k: self._terms(m) for k, m in self.members.items()}
        self.Sphi = sum(p for p, _ in self.cache.values()); self.Sld = sum(l for _, l in self.cache.values())

    def _J(self, Sphi, Sld, th=None):
        return -self.a*math.log(self.b0 + Sphi/2) - Sld + (th or self.th).logprior(self.wvar, self.lmean)

    def J(self): return self._J(self.Sphi, self.Sld)

    def J_full(self, th=None):
        """Recompute from scratch (audit)."""
        th = th or self.th; tt = [self._terms(m, th) for m in self.members.values()]
        return self._J(sum(p for p, _ in tt), sum(l for _, l in tt), th)

    def _delta(self, groups, removed):
        new = [self._terms(sorted(g)) for g in groups if g]
        Sp = self.Sphi + sum(p for p, _ in new) - sum(self.cache[k][0] for k in removed)
        Sl = self.Sld + sum(l for _, l in new) - sum(self.cache[k][1] for k in removed)
        return self._J(Sp, Sl) - self.J(), (groups, removed, new)

    def _apply(self, payload):
        groups, removed, new = payload; ids = []
        for k in removed:
            p, l = self.cache.pop(k); self.Sphi -= p; self.Sld -= l; del self.members[k]
        for g, (p, l) in zip(groups, new):
            if not g: continue
            k = self.next; self.next += 1; self.members[k] = sorted(g); self.cache[k] = (p, l)
            self.Sphi += p; self.Sld += l; ids.append(k)
            for i in g: self.z[i] = k
        return ids

    # ---------- shared-rule learning ----------
    def _Jtorch(self, W, T, t, lam, mods, A, alpha):
        """Torch J over the given (multi-table) modules plus cached single-table terms; differentiable in W, T, t, lam, A, alpha."""
        Sp = torch.tensor(self.Sphi_single); Sl = torch.tensor(self.Sld_single)
        for mem, N in mods:
            p, l = self._mt(mem, N, W, T, t, lam, A, alpha); Sp = Sp + p; Sl = Sl + l
        lp = -.5*(W**2).sum()/self.wvar - .5*(T**2).sum() - .5*(t**2).sum() - lam/self.lmean - .5*(A**2).sum() - .5*alpha**2
        return -self.a*torch.log(self.b0 + Sp/2) - Sl + lp

    def _refine(self, th, mods, use_env, iters=40):
        """Local maximisation of the full J from th (W only if not use_env).  Returns (J, theta)."""
        W = torch.tensor(th.W, requires_grad=not self.norole); T = torch.tensor(th.T, requires_grad=use_env)
        t = torch.tensor(th.t, requires_grad=use_env); rho = torch.tensor(math.log(max(th.lam, 1e-8)), requires_grad=use_env)
        A = torch.tensor(th.A, requires_grad=use_env and self.envf); al = torch.tensor(th.alpha, requires_grad=self.fk)
        params = ([] if self.norole else [W]) + ([T, t, rho] if use_env else []) + ([A] if use_env and self.envf else []) + ([al] if self.fk else [])
        opt = torch.optim.LBFGS(params, max_iter=iters, line_search_fn='strong_wolfe', tolerance_grad=1e-7, tolerance_change=1e-10)
        lamf = (lambda: torch.exp(rho)) if use_env else (lambda: 0.)
        def closure():
            opt.zero_grad(); v = -self._Jtorch(W, T, t, lamf(), mods, A, al); v.backward(); return v
        try: opt.step(closure)
        except RuntimeError: pass                                    # non-PD during line search: keep last iterate
        Wn, lamn = W.detach().numpy(), (float(torch.exp(rho)) if use_env else th.lam)
        if np.abs(Wn).max() < 1e-4: Wn = np.zeros_like(Wn)          # numerically zero: snap to the boundary state
        if lamn < 1e-6: lamn = 0.
        new = Theta(self.d, self.q, Wn, T.detach().numpy(), t.detach().numpy(), lamn, A.detach().numpy(), float(al.detach()))
        if not (np.all(np.isfinite(Wn)) and np.isfinite(lamn) and np.all(np.isfinite(new.T)) and np.all(np.isfinite(new.t)) and np.all(np.isfinite(new.A)) and np.isfinite(new.alpha)): return -math.inf, th
        try: return self.J_full(new), new
        except RuntimeError: return -math.inf, th                    # candidate outside the valid region: rejected

    def _wstart(self, mods, multi):
        """W start proposals: leading 1..q within-module directions; refined on W only."""
        Ys = np.concatenate([helmert(len(m)).T @ self.R[m] for m in multi]); S = Ys.T @ Ys/len(Ys)
        l, V = np.linalg.eigh(S); l, V = l[::-1], V[:, ::-1]
        s2 = (self.b0 + self.Sphi/2)/(self.a + 1); best = (-math.inf, None)
        for k in range(1, self.q + 1):
            W0 = np.zeros((self.d, self.q)); W0[:, :k] = V[:, :k]*np.sqrt(np.maximum(l[:k]/s2 - 1, .1))
            best = max(best, self._refine(Theta(self.d, self.q, W0, alpha=self.th.alpha), mods, False), key=lambda x: x[0])
        return best

    def _envstart(self, th, mods):
        """Environment start from th (lam = 0): ridge of posterior roles on mean target roles, then lam grid; full refine."""
        rows, tgt = [], []
        for m, N in mods:
            Rh = role_posterior_mean(self.R[m], N, th, self.k0, self._F(m) if self.envf else None)
            for i, Ni in enumerate(N):
                if Ni: rows.append(np.r_[Rh[Ni].mean(0), 1.]); tgt.append(Rh[i])
        A = np.array(rows); Bm = np.array(tgt)
        coef = np.linalg.solve(A.T @ A + np.eye(self.q + 1), A.T @ Bm)
        T0, t0_ = coef[:self.q].T, coef[self.q]; best = (-math.inf, th)
        for lam in LAM_GRID:
            best = max(best, self._refine(Theta(self.d, self.q, th.W, T0, t0_, lam, alpha=th.alpha), mods, True), key=lambda x: x[0])
        return best

    def theta_phase(self, max_rounds=5, tol=1e-6):
        """Route 1: continue from the current theta (start-up proposals when at a boundary state).
        Route 2 (restart=True, first round only): fresh start-up from W = 0, i.e. W proposals then environment proposals.
        The higher full J is kept; accepted updates never lower J."""
        t0 = time.time(); self.stats['theta_updates'] += 1
        multi = [m for m in self.members.values() if len(m) > 1]
        if not multi: return False
        single = [self.cache[k] for k, m in self.members.items() if len(m) == 1]
        self.Sphi_single = sum(p for p, _ in single); self.Sld_single = sum(l for _, l in single)
        mods = [(m, self._N(m)) for m in multi]; has_ref = any(any(N) for _, N in mods)
        cur = self.J_full(); changed = False
        for r in range(max_rounds):
            best = (cur, self.th)
            if self.norole:
                if self.fk: best = max(best, self._refine(self.th, mods, False), key=lambda x: x[0])
            elif self.th.wzero():
                best = max(best, self._wstart(mods, multi), key=lambda x: x[0])
            elif self.env and self.th.lam == 0 and has_ref:
                best = max(best, self._refine(self.th, mods, False), key=lambda x: x[0])
                best = max(best, self._envstart(self.th, mods), key=lambda x: x[0])
            else:
                best = max(best, self._refine(self.th, mods, self.env and self.th.lam > 0), key=lambda x: x[0])
            if self.restart and r == 0 and not self.norole and not self.th.wzero():
                fw = self._wstart(mods, multi)
                if fw[1] is not None:
                    best = max(best, fw, key=lambda x: x[0])
                    if self.env and has_ref: best = max(best, self._envstart(fw[1], mods), key=lambda x: x[0])
            if best[0] > cur + tol:
                cur, self.th = best; changed = True; self._recache()
            else: break
        self.stats['theta_seconds'] += time.time() - t0
        return changed

    # ---------- search (same candidate set as fkrole_model.Model) ----------
    def _cand(self, k):
        out = {self.z[j] for i in self.members[k] for j in self.nb[i]}
        keys = [c for c in self.members if c != k]
        if keys:
            cen = lambda c: self.R[self.members[c]].mean(0)
            M = np.array([cen(c) for c in keys]); c0 = cen(k)
            sim = M @ c0/(np.linalg.norm(M, axis=1)*np.linalg.norm(c0) + 1e-12)
            out |= {keys[i] for i in np.argsort(-sim)[:self.knn]}
        out.discard(k); return out

    def _after_accept(self):
        self.accepted += 1
        if self.upd == 'each' or (isinstance(self.upd, int) and self.accepted % self.upd == 0): self.theta_phase()

    def merge_phase(self):
        merges = 0
        while True:
            heap = []
            for k in list(self.members):
                for l in self._cand(k):
                    if k < l: heapq.heappush(heap, (-self._delta([self.members[k] + self.members[l]], [k, l])[0], k, l))
            progressed = False
            while heap:
                nd, k, l = heapq.heappop(heap)
                if k not in self.members or l not in self.members: continue
                if -nd <= 1e-9: break
                dJ, pay = self._delta([self.members[k] + self.members[l]], [k, l])
                if heap and -dJ > heap[0][0] + 1e-12: heapq.heappush(heap, (-dJ, k, l)); continue
                if dJ <= 1e-9: continue
                new = self._apply(pay)[0]; merges += 1; progressed = True; self._after_accept()
                for l2 in self._cand(new): heapq.heappush(heap, (-self._delta([self.members[new] + self.members[l2]], [new, l2])[0], min(new, l2), max(new, l2)))
            if not progressed: return merges                        # rebuilt heap under the latest theta found nothing

    def move_phase(self, max_pass=10):
        tot = 0
        for _ in range(max_pass):
            moved = 0
            for i in range(self.n):
                k = self.z[i]; best = (1e-9, None)
                cands = list(self._cand(k)) + ([None] if len(self.members[k]) > 1 else [])
                for l in cands:
                    rest = [x for x in self.members[k] if x != i]
                    if l is None: groups, rem = [rest, [i]], [k]
                    else: groups, rem = ([rest] if rest else []) + [self.members[l] + [i]], [k, l]
                    dJ, pay = self._delta(groups, rem)
                    if dJ > best[0]: best = (dJ, pay)
                if best[1] is not None: self._apply(best[1]); moved += 1; self._after_accept()
            tot += moved
            if not moved: break
        return tot

    def run(self):
        t0 = time.time(); self.accepted = 0; rounds = 0
        while True:
            rounds += 1; a = self.merge_phase(); b = self.move_phase(); c = self.theta_phase()
            self.log(f'round {rounds}: merges {a} moves {b} theta_changed {c} K={len(self.members)} J={self.J():.3f} '
                     f'lam={self.th.lam:.3g} |W|={np.linalg.norm(self.th.W):.3g} {time.time()-t0:.0f}s')
            if not (a or b or c): break
        audit = abs(self.J() - self.J_full())
        return dict(z=list(self.z), K=len(self.members), J=self.J(), audit_error=audit, seconds=time.time() - t0,
                    theta=dict(W_norm=float(np.linalg.norm(self.th.W)), W=self.th.W.tolist(), T=self.th.T.tolist(), t=self.th.t.tolist(), lam=self.th.lam, A=self.th.A.tolist(), alpha=self.th.alpha),
                    stats=self.stats)
