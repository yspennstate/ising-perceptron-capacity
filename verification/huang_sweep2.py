"""Stage-2 sweep: certify S_* < 0 on (old EXCL box) minus the Region-I star.

The original Region II sweep (huang_sweep.py) certifies S_* < 0 on K minus
EXCL_OLD = [0.95, 1.30] x [0.45, 0.66].  Region I (huang_region1.py) gives
S_* <= 0 on the star region {a* + t v(th): 0 <= t <= T(th)} with the
angle-dependent radii T_LONG/T_MID/T_CORE around the weak direction.  This
driver closes the remainder: every cell of EXCL_OLD that is not fully inside
the star is certified by the same dual-tangent bound (eval_cell), bisecting
down to MIN_SIDE = 1e-3 near the star boundary.

Star containment test (conservative): a cell is skipped only if the maximal
corner distance from a* is <= the minimum of T(th) over the cell's angular
range minus a safety margin; T is piecewise constant in the angular distance
to +-w, so the minimum over a range is the minimum over the zones it meets.

Run:  python huang_sweep2.py [nworkers]
"""

import os
import sys
import time
import math
from multiprocessing import Pool

import huang_np as nr
import huang_sweep as sw
import block3bc_exact as exact
from huang_region1 import (A1S, A2S, W_ANG, WEDGE_HALF, CONE_MID,
                           T_LONG, T_MID, T_CORE, omega_of)

# Stage-1 (huang_sweep.py) treats MIN_SIDE cells that OVERLAP its exclusion
# box as covered by this stage; those cells extend at most MIN_SIDE_1 = 0.002
# beyond the box, so this stage sweeps the box EXPANDED by 0.004 on every
# side, closing the sliver.
EXCL_OLD = (0.95 - 0.004, 1.30 + 0.004, 0.45 - 0.004, 0.66 + 0.004)
MIN_SIDE = 1e-3
SAFE = 5e-7      # includes the star-origin uncertainty (true a* vs decimals)
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, 'results')


def T_eff(theta):
    """Effective certified star radius for a single direction.

    Region I certifies each angular CELL out to min(t1, T(theta_center)),
    and cells can straddle the T-zone boundaries; a direction whose cell
    center fell in the smaller zone is certified only to the smaller radius.
    Cells adjacent to the WEDGE_HALF boundary come from 0.016-rad chunks
    (huang_region1.bands emits chunk width 0.016 for omega <= WEDGE_HALF +
    0.05, on both sides) split into at least two cells, so their width is
    <= 0.008; cells adjacent to CONE_MID come from 0.05-rad chunks, width
    <= 0.025.  Shrinking each zone by strictly more than the adjacent cell
    width makes T_eff(theta) <= every certificate that could apply:
      omega <= WEDGE_HALF - 0.012            -> T_LONG
      omega <= CONE_MID  - 0.030             -> T_MID
      otherwise                              -> T_CORE."""
    om = omega_of(theta)
    if om <= WEDGE_HALF - 0.012 - SAFE:
        return T_LONG
    if om <= CONE_MID - 0.030 - SAFE:
        return T_MID
    return T_CORE


def T_min_over(th_lo, th_hi):
    """Certified minimum of T_eff over an angular interval.

    Sampling a piecewise-constant function can miss a tiny sliver across a
    zone boundary.  The distance to the two weak-direction axes is triangular;
    its maximum is attained at an endpoint or at an axis-perpendicular peak.
    """
    vals = [omega_of(th_lo), omega_of(th_hi)]
    for k in range(-4, 5):
        peak = W_ANG + math.pi / 2 + k * math.pi
        if th_lo <= peak <= th_hi:
            vals.append(math.pi / 2)
    om_max = max(vals)
    if om_max <= WEDGE_HALF - 0.012 - SAFE:
        return T_LONG
    if om_max <= CONE_MID - 0.030 - SAFE:
        return T_MID
    return T_CORE


def in_star(a1lo, a1hi, a2lo, a2hi):
    """True only if the cell is certainly inside the Region-I star."""
    corners = [(a1lo, a2lo), (a1lo, a2hi), (a1hi, a2lo), (a1hi, a2hi)]
    rmax = max(math.hypot(c1 - A1S, c2 - A2S) for (c1, c2) in corners)
    if rmax < T_CORE - SAFE:
        return True                       # inside the everywhere-radius
    # if the cell contains a*, the T_CORE test above is the only safe one
    if a1lo - SAFE <= A1S <= a1hi + SAFE and a2lo - SAFE <= A2S <= a2hi + SAFE:
        return False
    ths = [math.atan2(c2 - A2S, c1 - A1S) for (c1, c2) in corners]
    # angular interval of the cell as seen from a* (cell is away from a*,
    # so the span is < pi and the corner hull brackets it)
    th0, th1 = min(ths), max(ths)
    if th1 - th0 > math.pi:               # wrapped; rotate branch
        ths = [t + 2 * math.pi if t < 0 else t for t in ths]
        th0, th1 = min(ths), max(ths)
    return rmax <= T_min_over(th0, th1) - SAFE


def cert_cell(job, depth=0):
    a1lo, a1hi, a2lo, a2hi = job
    import huanggrid as hg
    if in_star(a1lo, a1hi, a2lo, a2hi):
        return True, 0, None              # Region I covers it
    if hg.outside_K(a1lo, a1hi, a2lo, a2hi):
        return True, 0, None
    val = sw.eval_cell(a1lo, a1hi, a2lo, a2hi)
    if not (val is not None and val < 0):
        # small cells near the maximizer: mean-value form restores the
        # dual-tangent / constraint gradient cancellation
        if (a1hi - a1lo) < 0.004 and (a2hi - a2lo) < 0.004:
            val2 = sw.eval_cell_mv(a1lo, a1hi, a2lo, a2hi)
            if val2 is not None:
                val = val2
    if val is not None and val < 0:
        return True, 1, None
    if (a1hi - a1lo) < MIN_SIDE and (a2hi - a2lo) < MIN_SIDE:
        return False, 1, (str(val), job)
    if (a1hi - a1lo) >= (a2hi - a2lo):
        m = 0.5 * (a1lo + a1hi)
        subs = [(a1lo, m, a2lo, a2hi), (m, a1hi, a2lo, a2hi)]
    else:
        m = 0.5 * (a2lo + a2hi)
        subs = [(a1lo, a1hi, a2lo, m), (a1lo, a1hi, m, a2hi)]
    ok_all, ncells, worst = True, 0, None
    for s in subs:
        ok, nc, w = cert_cell(s, depth + 1)
        ok_all = ok_all and ok
        ncells += nc
        if not ok and worst is None:
            worst = w
    return ok_all, ncells, worst


def worker(job):
    from core import set_prec
    set_prec(50)
    t0 = time.time_ns()
    ok, nc, worst = cert_cell(job)
    return (job, ok, nc, worst,
            (time.time_ns() - t0) // 1_000_000)


def _init():
    from core import set_prec
    set_prec(50)


def build_jobs():
    a1lo, a1hi, a2lo, a2hi = EXCL_OLD
    n1, n2 = 20, 12
    jobs = []
    for i in range(n1):
        for j in range(n2):
            jobs.append((a1lo + (a1hi - a1lo) * i / n1,
                         a1lo + (a1hi - a1lo) * (i + 1) / n1,
                         a2lo + (a2hi - a2lo) * j / n2,
                         a2lo + (a2hi - a2lo) * (j + 1) / n2))
    return jobs, n1, n2


def proof_source_paths():
    import core
    import huanggrid as hg
    import huang_hessian as hh
    import huang_region1 as r1
    return {'huang_sweep2.py': __file__, 'huang_sweep.py': sw.__file__,
            'huang_region1.py': r1.__file__,
            'block3bc_exact.py': exact.__file__, 'core.py': core.__file__,
            'huanggrid.py': hg.__file__, 'huang_hessian.py': hh.__file__,
            'huang_np.py': nr.__file__}


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() - 2)
    jobs, n1, n2 = build_jobs()
    print(f"{len(jobs)} top cells over EXCL_OLD, {nw} workers, "
          f"MIN_SIDE={MIN_SIDE}", flush=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    fails = 0
    total = 0
    records = []
    schedule = [[repr(x) for x in job] for job in jobs]
    job_index = {job: i for i, job in enumerate(jobs)}
    with Pool(nw, initializer=_init) as pool, \
            open(os.path.join(RESULTS_DIR, 'huang_sweep2.log'), 'w',
                 encoding='utf-8', newline='\n') as log:
        for k, res in enumerate(pool.imap_unordered(worker, jobs)):
            job, ok, nc, worst, dt_ms = res
            total += nc
            records.append(dict(index=job_index[job],
                                cell=[repr(x) for x in job],
                                ok=bool(ok), leaves=int(nc),
                                worst=None if worst is None else repr(worst),
                                runtime_milliseconds=int(dt_ms)))
            if not ok:
                fails += 1
                line = f"FAIL {job} worst={worst}"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
            if (k + 1) % 24 == 0:
                print(f"  {k+1}/{len(jobs)} top cells, {total} leaves, "
                      f"{fails} fails, {time.time()-t0:.0f}s", flush=True)
        log.write(f"total_leaves={total} fails={fails}\n")
    records.sort(key=lambda row: row['index'])
    sources = exact.source_hashes(proof_source_paths())
    payload = {
        'schema_version': 1, 'kind': 'huang_sweep2_manifest',
        'source_sha256': sources, 'runtime': exact.runtime_record(50, nw),
        'policy': {'n1': n1, 'n2': n2,
                   'EXCL_OLD': [repr(x) for x in EXCL_OLD],
                   'MIN_SIDE': repr(MIN_SIDE), 'SAFE': repr(SAFE)},
        'schedule': schedule,
        'schedule_sha256': exact.payload_sha256(schedule, omit=()),
        'records': records, 'total_leaves': total, 'failures': fails,
    }
    payload['artifact_sha256'] = exact.payload_sha256(
        payload, omit=('artifact_sha256',))
    exact.write_json_atomic(
        os.path.join(RESULTS_DIR, 'huang_sweep2.json'), payload)
    print(f"DONE: {total} leaves, {fails} fails, {time.time()-t0:.0f}s",
          flush=True)
    if fails:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
