# The Vorticity-Immune Subspace, Kirchhoff Circulation Rank, and Exact Topological Obstructions to Non-Reversible Acceleration of Finite Markov Chains

**Author:** Lluis Eriksson (ORCID: [0009-0006-7494-9040](https://orcid.org/0009-0006-7494-9040))
**Licenses:** Manuscript `CC-BY-4.0`, Code `MIT`

## Main Results
1. **Exact Schur-Complement & Shorted-Operator Limit (Theorem 2.1):** Derives the exact infinite-vorticity limit $\lim_{\gamma\to\infty}\sigma^2(f, L+\gamma D_\pi^{-1}J)$ as the Dirichlet-orthogonal projection onto $\ker(J)$ and the exact continuous-time holding-time decomposition $\sigma^2(f,Q)=\sum_i(\pi_i/q_i)f_i^2 + \sum_i\pi_i q_i\operatorname{Var}_{P(i,\cdot)}(v)$.
2. **Exact Block-Bipartite Characterization of the Vorticity-Immune Subspace (Theorem 3.1):** Proves $\dim \mathcal{I}(G) = c(G) + b_{\mathrm{bridge}}(G) + b_{\mathrm{bip}}(G)$ for every finite graph $G$, characterizing all observables immune to every non-reversible perturbation of arbitrary strength.
3. **Exact Factor-Criticality Equivalence for Global Variance Collapse (Theorem 4.1):** Proves that simultaneous global asymptotic-variance collapse $\lim_{\gamma\to\infty}V^*(L+\gamma D_\pi^{-1}J)=0$ holds for a single circulation $J\in\mathcal{Z}_1(G)$ if and only if $\rho_{\mathrm{circ}}(G)=n-1$ if and only if $G$ is factor-critical (via Lovász's odd ear decomposition and Schur complements), establishing exact Courant–Fischer variance floors $2/\lambda_{n+1-\nu_{\mathrm{circ}}}(-L)$ for all non-factor-critical graphs (including all even-order and bipartite graphs).
4. **Kirchhoff Circulation Rank Bounds & Strict Separation from Tutte Matching Rank (Theorem 4.4):** Proves the Block–Tutte upper bound $\rho_{\mathrm{circ}}(G)\le \sum_{|B|\ge 3} 2\min_{v\in B}\nu(B-v)$ (sharp across all 1,252 non-empty graphs with $n\le 7$) and proves strict separation at $n=10,12,14$ via independent-set and bipartite doubly-zero-sum obstructions.
5. **Exact Chebyshev Trace Collapse & Bottleneck Decoupling (Theorem 5.1):** Derives the exact 50-digit-verified Chebyshev trace identity on $C_n$ and demonstrates spectral-gap vs. asymptotic-variance decoupling on bottleneck cycles $C_n(\delta)$.

## Reproduction
```bash
python scripts/verify_kirchhoff_vorticity.py
pytest -q tests/test_kirchhoff_vorticity.py
python scripts/make_figures.py
```
