# The Ising perceptron capacity: verifying the outstanding numerical conditions

The storage capacity of the Ising perceptron was conjectured by Krauth and
Mezard (1989) to concentrate at an explicit constant alpha_* ~ 0.833. Ding and
Sun proved the matching lower bound and Huang the matching upper bound, each
conditional on a numerical hypothesis about a low-dimensional variational
problem, checked by those authors only in floating point. Huang's rigorous
interval arithmetic reached every constant in his upper bound except the main
**Condition 1.3** -- nonpositivity, over the whole plane, of a two-variable
rate function whose supremum is not attained.

This project verifies both conditions in full, and re-establishes the shared
parameter rectangle, in interval arithmetic (Arb via `python-flint`).

## What is verified

- **Parameter rectangle** (Ding-Sun Prop. 1.3):
  `verification/block1_gardner.py`, 13/13 certified.
- **Huang Condition 1.3, bulk** (the previously-open part):
  `verification/huang_sweep.py` and `huang_sweep2.py`. Reparametrizing the
  functional into the moment coordinates of `(X, tanh X)` compresses the
  plane onto the compact moment body and makes the entropy a per-cell linear
  function by convex duality; the rate function is certified <= 0 on the
  whole body away from a star region around its single degenerate maximizer.
- **Huang Condition 1.3, the maximizer**: `verification/huang_region1.py`.
  Ray-concavity certificates of an affine-tilt majorant along a fan of
  directions; the ill-conditioned entropy Hessian is never inverted -- it is
  bounded through `B_Lambda = E[f f^T max_Lambda sech^2(lambda . f)]` over
  sublevel-set localizations of the dual, certified by one-dimensional
  mean-value sweeps.
- **Ding-Sun Condition 1.2**: the value grids (`block3a_grid.py`), the
  corrected near-one chain (`block2_near_one.py` -- the constants printed in
  Ding-Sun Lemma 8.2 are wrong; with the certified values the same proof
  closes on [0.982, 1) and the grid covers the difference), and the middle
  interval with its degenerate zero (`block3bc.py`: derivative signs plus a
  certified second derivative).

The certificates live in `verification/results/`. The paper's soundness-audit
remark records the two implementation errors that independent cross-checks
caught and fixed; all certificates postdate the fixes.

## Requirements and reproduction

Re-checking the certificates (Arb ball arithmetic through `python-flint`) needs:

- **CPython 3.12**
- **python-flint 0.9.0**, built against **FLINT 3.6.0**
- **numpy** and **scipy** -- used by the near-one block and the nonrigorous
  companion; any recent version, since they never enter a certified inequality

The certificates pin the toolchain: a different `python-flint`/FLINT version is
rejected outright, and the Block 3a and star-interior certificates additionally
record the interpreter and report a runtime mismatch under a CPython other than
3.12. The arb arithmetic does not depend on the interpreter -- it is fixed by
the FLINT version -- so the underlying numbers are identical (the star matrix
agrees bit for bit across interpreters).

```
cd verification
python verify_all.py          # re-checks the whole chain from logs + quick blocks
python huang_sweep.py         # Region II stage 1 (parallel; ~minutes)
python huang_region1.py       # Region I star certificates (parallel; ~1 h)
python huang_sweep2.py        # Region II stage 2 (parallel)
python block3a_grid.py        # DS value grids (hours: a few slow tail cells)
python block3bc.py            # DS middle interval
```

`verification/huang_np.py` is a nonrigorous numerical companion used only to
choose per-cell duals, tilts, anchors, and candidate boxes; it is not part of
any certificate. Every certified comparison is a ball inequality; every
decimal constant enters as an exact rational; the parameters
(alpha, q, psi) enter as balls covering the certified rectangle.

## Layout

```
verification/          interval-arithmetic verification programs
verification/results/  certificates, logs, and replay records
paper/                 manuscript (main.tex, main.pdf)
```
