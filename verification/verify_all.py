"""Top-level reproducible certificate for the Krauth-Mezard verification.

Checks, in order:
  1. Block 1  -- the Ding-Sun parameter rectangle (Prop 1.3), 13 checks
                 (runs block1_gardner.py).
  2. Huang Condition 1.3, Region I -- the constructive moment-body interior
     certificate and the star around the degenerate maximizer, from
     results/huang_star_interior.json and results/huang_region1.json.
  3. Huang Condition 1.3, Region II -- the bulk sweeps, from
     results/huang_sweep.log (huang_sweep.py, K minus EXCL_OLD) and
     results/huang_sweep2.log (huang_sweep2.py, EXCL_OLD minus the star).
  4. Consistency of the degenerate point: the one-sided upper bound
     S_*(1,0) <= 1e-4 (the analytic value is 0 by Huang's identities).
  5. Ding-Sun Condition 1.2: block2 (near one), block3a grid logs, and
     block3bc (middle interval / degenerate zero) results.

Each long computation writes its own log/JSON under results/; this driver
re-checks their outcomes and re-runs the cheap ones inline.

Usage:  python verify_all.py
"""

import warnings
warnings.filterwarnings('ignore')
import json
import subprocess
import sys
import os
import hashlib
from decimal import Decimal
os.environ.setdefault('HUANG_GRID_N', '2700')   # the resolution of record
from flint import arb
from core import set_prec, dec, endpoints, PSI, Q
CREATE_FLAGS = (getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))


def banner(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70, flush=True)


def check_log(path, needle_fail="FAIL"):
    """(exists, completed_line, nfails) for a sweep-style log."""
    if not os.path.exists(path):
        return False, None, None
    fails = 0
    last = ''
    with open(path) as f:
        for line in f:
            if line.startswith(needle_fail):
                fails += 1
            if line.strip():
                last = line.strip()
    return True, last, fails


def _sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def validate_region1_manifest(d, r1):
    """Fast structural/Arb validation of a Region-I replay manifest."""
    try:
        import flint
        import huang_np

        r1.set_prec(50)
        if d.get('schema_version') != 2:
            return False, 'schema_version'
        policy = d.get('certificate_policy', {})
        if policy != dict(precision_bits=50, lbox_quant_digits=12,
                          zq_quant_digits=10):
            return False, 'certificate_policy'
        runtime = d.get('runtime', {})
        if (runtime.get('precision_bits') != 50
                or runtime.get('python_flint') != flint.__version__
                or runtime.get('flint') != flint.__FLINT_VERSION__):
            return False, 'runtime'

        proof_sources = {
            'huang_region1.py': r1.__file__,
            'core.py': r1.core.__file__,
            'huanggrid.py': r1.hg.__file__,
            'huang_hessian.py': r1.hh.__file__,
            'huang_np.py': huang_np.__file__,
        }
        hashes = {name: _sha256(path) for name, path in proof_sources.items()}
        if d.get('source_sha256') != hashes['huang_region1.py']:
            return False, 'source_sha256'
        if d.get('dependency_sha256') != hashes:
            return False, 'dependency_sha256'

        expected = {tuple(x) for x in r1.bands()}
        rows = d.get('results', [])
        jobs = [tuple(x.get('band', ())) for x in rows]
        if (len(jobs) != len(expected) or len(jobs) != len(set(jobs))
                or set(jobs) != expected):
            return False, 'schedule'

        far_z = r1._exact_decimal('5.0000000000')
        for row in rows:
            if row.get('ok') is not True:
                return False, 'failed_row'
            lbox = row.get('lbox')
            if (not isinstance(lbox, list) or len(lbox) != 4
                    or not all(isinstance(x, str) for x in lbox)
                    or not all(Decimal(x).as_tuple().exponent == -12
                               for x in lbox)):
                return False, 'lbox_schema'
            box = tuple(r1._exact_decimal(x) for x in lbox)
            r1._validate_lbox(box)
            if row.get('pad_mult') not in (1.0, 1.6, 2.4):
                return False, 'pad_mult'

            l1lo, _, l2lo, _ = box
            cert = row.get('root_certificate', {})
            mode = cert.get('mode')
            zq_s = cert.get('zq')
            xfar = r1.SQ_PSI_B * far_z
            gfar = l1lo * xfar + l2lo * xfar.tanh()
            gfar_lo, _ = endpoints(gfar)
            if not (gfar_lo > 0 and cert.get('g_far_lower') == str(gfar_lo)):
                return False, 'root_far_guard'

            l2lb, l2ub = endpoints(l2lo)
            sum_lo, sum_hi = endpoints(l1lo + l2lo)
            if mode == 'l2_nonnegative':
                if not (zq_s == '0' and cert.get('g_zq') == '0_exact'
                        and l2lb >= 0
                        and cert.get('condition_lower') == str(l2lb)):
                    return False, 'root_l2_mode'
            elif mode == 'derivative_nonnegative':
                if not (zq_s == '0' and cert.get('g_zq') == '0_exact'
                        and l2lb < 0 and sum_lo >= 0
                        and cert.get('condition_lower') == str(sum_lo)):
                    return False, 'root_derivative_mode'
            elif mode == 'positive_root_outer':
                if (not isinstance(zq_s, str)
                        or Decimal(zq_s).as_tuple().exponent != -10):
                    return False, 'root_zq_schema'
                zq = r1._exact_decimal(zq_s)
                if not (zq > 0 and far_z >= zq and l2ub < 0 and sum_hi < 0):
                    return False, 'root_domain'
                x = r1.SQ_PSI_B * zq
                g = l1lo * x + l2lo * x.tanh()
                sech2 = 1 / (x.cosh() * x.cosh())
                gp = r1.SQ_PSI_B * (l1lo + l2lo * sech2)
                glo, _ = endpoints(g)
                gplo, _ = endpoints(gp)
                if not (glo > 0 and gplo > 0
                        and cert.get('g_zq_lower') == str(glo)
                        and cert.get('gprime_zq_lower') == str(gplo)):
                    return False, 'root_arb_guard'
            else:
                return False, 'root_mode'
        return True, 'ok'
    except Exception as exc:
        return False, f'exception:{type(exc).__name__}'


def validate_star_interior_certificate(path):
    """Replay the constructive inball certificate exactly."""
    try:
        import huang_star_interior as interior
        payload = interior.verify_certificate(path)
        return True, 'ok', payload
    except Exception as exc:
        return False, f'exception:{type(exc).__name__}:{exc}', None


def validate_sweep_manifest(path, module, stage):
    """Validate a complete source-bound Huang Region-II sweep artifact."""
    try:
        import flint
        import block3bc_exact as exact

        data = exact.load_json(path)
        kind = 'huang_sweep_manifest' if stage == 1 \
            else 'huang_sweep2_manifest'
        if (data.get('schema_version') != 1 or data.get('kind') != kind
                or data.get('failures') != 0):
            return False, 'schema/verdict', data
        if data.get('artifact_sha256') != exact.payload_sha256(
                data, omit=('artifact_sha256',)):
            return False, 'artifact_sha256', data
        if data.get('source_sha256') != exact.source_hashes(
                module.proof_source_paths()):
            return False, 'source_sha256', data
        runtime = data.get('runtime', {})
        if (runtime.get('precision_bits') != 50
                or not isinstance(runtime.get('workers'), int)
                or isinstance(runtime.get('workers'), bool)
                or runtime.get('workers') <= 0
                or runtime.get('python_flint') != flint.__version__
                or runtime.get('flint') != flint.__FLINT_VERSION__):
            return False, 'runtime', data
        if stage == 1:
            jobs = module.build_jobs(48)[0]
            expected_policy = {
                'coarse': 48, 'A1MAX': repr(module.A1MAX),
                'A2MAX': repr(module.A2MAX),
                'MIN_SIDE': repr(module.MIN_SIDE),
                'MAX_DEPTH': module.MAX_DEPTH}
        else:
            jobs, n1, n2 = module.build_jobs()
            expected_policy = {
                'n1': n1, 'n2': n2,
                'EXCL_OLD': [repr(x) for x in module.EXCL_OLD],
                'MIN_SIDE': repr(module.MIN_SIDE), 'SAFE': repr(module.SAFE)}
        schedule = [[repr(x) for x in job] for job in jobs]
        if (data.get('policy') != expected_policy
                or data.get('schedule') != schedule
                or data.get('schedule_sha256') != exact.payload_sha256(
                    schedule, omit=())):
            return False, 'policy/schedule', data
        rows = data.get('records', [])
        if ([row.get('index') for row in rows] != list(range(len(jobs)))
                or [row.get('cell') for row in rows] != schedule
                or not all(row.get('ok') is True for row in rows)):
            return False, 'records', data
        leaves = sum(row.get('leaves', -1) for row in rows)
        if leaves <= 0 or leaves != data.get('total_leaves'):
            return False, 'leaf count', data
        return True, 'ok', data
    except Exception as exc:
        return False, f'exception:{type(exc).__name__}', None


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    res = os.path.join(here, 'results')
    outcomes = {}

    banner("Block 1: Ding-Sun parameter rectangle (Proposition 1.3)")
    r = subprocess.run([sys.executable, '-B',
                        os.path.join(here, "block1_gardner.py")],
                       creationflags=CREATE_FLAGS)
    outcomes['DS Block 1 (rectangle)'] = (r.returncode == 0)

    banner("Huang Condition 1.3 / Region I: moment-body interior")
    interior_path = os.path.join(res, 'huang_star_interior.json')
    interior_ok, interior_reason, interior_data = \
        validate_star_interior_certificate(interior_path)
    print(f"huang_star_interior.json: "
          f"{'PASS' if interior_ok else 'FAIL'} ({interior_reason})"
          + (f" {interior_data['certificate_sha256']}"
             if interior_ok else ''))
    outcomes['Huang Region I (star interior)'] = interior_ok

    banner("Huang Condition 1.3 / Region I: star region certificates")
    p = os.path.join(res, 'huang_region1.json')
    ok = False
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
        nfail = d.get('fails', None)
        n = len(d.get('results', []))
        # A summary with one fabricated result is not evidence for the star.
        # The schedule is deterministic and must be represented exactly.
        try:
            import huang_region1 as _r1
            manifest_ok, manifest_reason = validate_region1_manifest(d, _r1)
            star_ok = (abs(float(d.get('star', {}).get('S0F', float('nan')))
                       - _r1.S0F) < 1e-15 and
                       float(d.get('star', {}).get('ORIG', -1)) >= 1e-7)
            complete_jobs = manifest_ok and star_ok
        except Exception as exc:
            complete_jobs = False
            manifest_reason = f'exception:{type(exc).__name__}'
        ok = (nfail == 0) and complete_jobs
        print(f"huang_region1.json: {n} band jobs, fails={nfail}, "
              f"manifest={manifest_reason}")
        if ok:
            st = d['star']
            print(f"  star: T_LONG={st['T_LONG']} T_MID={st['T_MID']} "
                  f"T_CORE={st['T_CORE']} (W_ANG={st['W_ANG']})")
    else:
        print("MISSING results/huang_region1.json -- run huang_region1.py")
    outcomes['Huang Region I (star)'] = ok

    banner("Huang Condition 1.3 / Region II: bulk sweeps")
    import re
    import huang_sweep as _sw1
    import huang_sweep2 as _sw2
    ok1, why1, data1 = validate_sweep_manifest(
        os.path.join(res, 'huang_sweep.json'), _sw1, 1)
    ok2, why2, data2 = validate_sweep_manifest(
        os.path.join(res, 'huang_sweep2.json'), _sw2, 2)
    print(f"huang_sweep.json: {'PASS' if ok1 else 'FAIL'} ({why1})"
          + (f" leaves={data1['total_leaves']}" if ok1 else ''))
    print(f"huang_sweep2.json: {'PASS' if ok2 else 'FAIL'} ({why2})"
          + (f" leaves={data2['total_leaves']}" if ok2 else ''))
    outcomes['Huang Region II (sweeps)'] = ok1 and ok2

    banner("Sweep rectangle contains the moment body: K subset R")
    set_prec(60)
    import huanggrid as hg
    # K subset {|a1| <= h(1,0) = E|X|, |a2| <= h(0,1) = E|M|} (support box);
    # the sweeps cover R = [-1.31, 1.31] x [-0.70, 0.70].
    h10 = hg.h_support_upper(1, 0)
    h01 = hg.h_support_upper(0, 1)
    okK = (h10 < dec('1.31')) and (h01 < dec('0.70'))
    print(f"E|X| <= {h10} < 1.31 and E|M| <= {h01} < 0.70: {okK}")
    outcomes['K inside sweep rectangle'] = bool(okK)

    banner("Degenerate point: S_*(1,0) upper bound (analytic value 0)")
    gx = hg.get_x_grid()
    gz = hg.get_zt_grid()
    s0 = (1 - Q).sqrt()
    a1s = PSI * (1 - Q)
    a2s = Q
    val = hg.S_moment(a1s, a2s, s0,
                      duals=[(arb(1), arb(0), hg.Phi_of(arb(1), arb(0)))],
                      gz=gz, gx=gx)[0]
    _, vhi = endpoints(val)
    near0 = vhi < dec('0.0001')
    print(f"S_*(1,0) upper enclosure: {val}  (<= 1e-4: {near0})")
    outcomes['S_*(1,0) <= 1e-4'] = bool(near0)

    banner("Ding-Sun Condition 1.2: near-one block (block2)")
    r = subprocess.run([sys.executable, '-B',
                        os.path.join(here, "block2_near_one.py")],
                       creationflags=CREATE_FLAGS)
    outcomes['DS Block 2 (near one)'] = (r.returncode == 0)

    banner("Ding-Sun Condition 1.2: grid logs (block3a) and middle (block3bc)")
    try:
        import block3a_singlerun as _b3a_assemble
        cert3a = _b3a_assemble.verify_certificate(
            os.path.join(res, 'block3a_certificate.json'))
        ok3a = True
        print("block3a_certificate.json: PASS "
              f"{cert3a['certificate_sha256']}")
    except Exception as exc:
        ok3a = False
        print("block3a_certificate.json: INCOMPLETE/FAIL "
              f"({type(exc).__name__}: {exc})")
    outcomes['DS Block 3a (grids)'] = ok3a
    try:
        import block3bc_assemble as _b3bc_assemble
        cert3 = _b3bc_assemble.verify_certificate(
            os.path.join(res, 'block3bc_certificate.json'))
        ok3 = True
        print("block3bc_certificate.json: PASS "
              f"{cert3['certificate_sha256']}")
    except Exception as exc:
        ok3 = False
        print("block3bc_certificate.json: INCOMPLETE/FAIL "
              f"({type(exc).__name__}: {exc})")
    outcomes['DS Block 3bc (middle)'] = ok3

    banner("Summary")
    allok = True
    for k, v in outcomes.items():
        print(f"{'PASS' if v else 'FAIL':4}  {k}")
        allok = allok and v
    print(f"\n{'ALL CERTIFICATES PASS' if allok else 'INCOMPLETE / FAILURES'}")
    if not allok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
