import block3bc as b3, dsfun, core, time
from core import endpoints
from fractions import Fraction
core.set_prec(120)
def d2pg_bits(tlo, thi, ib, ob):
    A, lam = b3._cell(tlo, thi)
    ellp = dsfun.ell_prime(A)
    lo, _ = endpoints(ellp)
    if not (lo > 0): return None
    H2 = -(1 - b3.Q) / (2 * A * ellp)
    P2 = 2 * b3.PSI * (1 - b3.Q) / ((1 + lam) ** 3) + dsfun.I_second_box(lam, inner_tol_bits=ib, outer_tol_bits=ob)
    return H2 + P2
tlo, thi = Fraction(-19, 100), Fraction(-189999, 1000000)   # tiny b_neg cell, width 1e-6, lam ~ -0.1268
print('tiny b_neg cell tau=[%s,%s] (real body, escalating bits)' % (tlo, thi), flush=True)
for ib, ob in [(14, 12), (22, 18), (30, 24)]:
    t0 = time.time()
    v = d2pg_bits(tlo, thi, ib, ob)
    if v is None:
        print('  bits(%d,%d): ellp<=0' % (ib, ob), flush=True); continue
    lo, hi = endpoints(v); r = (float(hi) - float(lo)) / 2; mid = (float(hi) + float(lo)) / 2
    print('  bits(%d,%d): PGpp mid=%.5f rad=%.3e  certifies_>0=%s  %.0fs' % (ib, ob, mid, r, float(lo) > 0, time.time() - t0), flush=True)
print('VERDICT: rad falls below mid as bits rise -> precision certifies (simpler); rad holds >mid -> body needs structural fix', flush=True)
