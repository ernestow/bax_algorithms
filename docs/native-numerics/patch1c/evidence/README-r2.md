# Patch 1C — native reconstruction qualification

**Current correction: see [LINE_SEARCH_REMEDIATION.md](LINE_SEARCH_REMEDIATION.md). The text below and the original illustrated guide describe the r1 experiment, not the current solver or acceptance.**

# Phase 8 Patch 1C — experimental native reconstruction

**Status: implemented, not accepted. Stop-and-review gate failed in authoring CPU environment.**

This first delivery contains the native beam equations and one joint FP64 L-BFGS-B call using the frozen Patch 1B numerical library. It deliberately does not change the default SciPy BAX path or add a selectable production backend before qualification. No independent fit substitution, silent fallback, new environment, or new performance campaign.

## Reproduction

Use the existing `xopt-numerics-dev` environment. The package runner verifies the BAX Reference B revision, Xopt Phase 7 revision and frozen numerical library source. It creates/reuses a detached worktree of the existing numerical repository, then puts the three verified source trees on PYTHONPATH. It does not install or upgrade dependencies. It runs the focused CPU/CUDA equation and failure tests and the frozen qualification harness, preserving evidence in Downloads even on failure. A nonzero result is expected if the convergence gate fails again. Do not commit or push this experimental patch as qualified.

The fixed fixture is `manufactured-input.npz` (two well-conditioned 11-point scans, covariance triples [2,.3,1] and [1,.1,2], seed 2718, relative Gaussian noise 0.003). The generator is retained in `qualify.py` for provenance, but the runner uses the frozen arrays. Capped and tightened joint and single-scan comparisons use the same arrays. Production maxiter=20, maxls=20, history=10, ftol=2.220446049250313e-9, gtol=1e-5; tightened maxiter=5000, ftol=1e-13, gtol=1e-10. The existing native solver uses feasible Armijo backtracking, not SciPy's line search. Both compare relative function reduction to max(1, |old|, |new|) and projected-gradient infinity norm; termination order and line-search behavior can differ. No threshold has been relaxed.

`authoring-cpu.json` records the initial CPU comparison. The authoring environment is PyTorch 2.10.0+cpu, not Fedora's pinned runtime. Because GP dependencies are absent locally, the authoring comparison extracted the unmodified top-level numerical functions from the exact Reference B emittance.py (Git blob 550fc7f6a110e700606b2cd17e03783a1695dd13) and ran them with the Reference B precision checks. Fedora must import the actual complete module. CUDA has not been tested in authoring.

## Scientific limitations and next decision

All finite fixed-point and initialization comparisons passed. The captured initial population repeated deterministically; no new invalid emittance values appeared. However all three tightened native fits returned LINE_SEARCH_FAILED, whereas SciPy reported convergence. Emittance tolerance alone is not sufficient to pass. The captured 20-iteration loss also differs. The first captured population is not a parent/trial replacement comparison; the 95% selection and 1% reference-best gates remain pending, as do separate full workloads, backend configuration and HTTP qualification. Do not activate native reconstruction in BAX until the convergence blocker has been reviewed and resolved.

Next engineering step after Fedora confirmation: review the native L-BFGS-B line search on this nonsmooth L1 objective, with a separately selected compatibility implementation if needed to preserve the frozen solver and golden replay. Do not re-label failed fits as converged or substitute a smoothed objective.
