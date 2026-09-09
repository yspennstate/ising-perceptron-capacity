import dsfun, core, time
from core import endpoints, dec
# Settle: is I_second_box's negative-branch moderate degradation PRECISION or FUNDAMENTAL (outer z-weight)?
tests = [
    ("same box, prec 60  bits(18,15)", 60, 4.0, 6.0, 18, 15),
    ("same box, prec 140 bits(34,28)", 140, 4.0, 6.0, 34, 28),
    ("small-z box, prec 60 (isolate high-z outer weight)", 60, 2.0, 6.0, 18, 15),
    ("small-z box, prec 140", 140, 2.0, 6.0, 34, 28),
]
for label, prec, zhi, xhi, ib, ob in tests:
    core.set_prec(prec)
    t0 = time.time()
    try:
        v = dsfun.I_second_box(dec('-0.127'), zlo=-7.5, zhi=zhi, xhi=xhi, inner_tol_bits=ib, outer_tol_bits=ob)
        lo, hi = endpoints(v); lo, hi = float(lo), float(hi)
        print("%-52s -> rad=%.3e  I2=[%.4f,%.4f]  %.0fs" % (label, (hi-lo)/2, lo, hi, time.time()-t0), flush=True)
    except Exception as e:
        print("%-52s -> %s: %s  %.0fs" % (label, type(e).__name__, str(e)[:50], time.time()-t0), flush=True)
print("VERDICT: if rad shrinks a lot with precision -> PRECISION (restrict+more bits may suffice). If rad stays huge at high prec but small-z converges -> the OUTER z-weight is fundamental (need mean-value enclosure).", flush=True)
