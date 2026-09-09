"""Patch the paper's inventory paragraph with the final block3bc counts,
read from the run evidence itself (same parsing as the assembler).

Dry run (default): print the sentence that would be installed.
Apply:  python update_paper_counts.py apply
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, '..', 'paper', 'main.tex')

sys.path.insert(0, HERE)
from block3bc_assemble import part_lines  # noqa: E402


def counts(paths, kind):
    ok, bad = [], []
    for p in paths:
        fp = os.path.join(HERE, 'results', p)
        if os.path.exists(fp):
            o, b = part_lines(fp, kind)
            ok += o
            bad += b
    return len(ok), sum(int(c) for (_, _, c) in ok), len(bad)


def main():
    bp_ch, bp_cells, bp_f = counts(['block3bc_iso.txt'], 'b_pos')
    bn_ch, bn_cells, bn_f = counts(['block3bc_bneg.txt',
                                    'block3bc_bneg_midleft.txt',
                                    'block3bc_bneg_right.txt'], 'b_neg')
    c_ch, c_cells, c_f = counts(['block3bc_c.txt'], 'c')
    sentence = (
        "Ding--Sun part~(b), $%d$ certified cells on the positive interval "
        "and $%d$ mean-value cells on the negative interval (the latter as "
        "the union of three overlapping certified ranges, with the "
        "$|\\mathrm{PG}''|$ bound validated against a $57$-point certified "
        "$I''$ grid); and part~(c), $%d$ cells." % (bp_cells, bn_cells,
                                                    c_cells))
    print(f"b_pos: {bp_ch} chunks / {bp_cells} cells / {bp_f} fails")
    print(f"b_neg: {bn_ch} chunks / {bn_cells} cells / {bn_f} fails")
    print(f"c:     {c_ch} chunks / {c_cells} cells / {c_f} fails")
    print("\nSentence:\n" + sentence)
    if len(sys.argv) > 1 and sys.argv[1] == 'apply':
        tex = open(TEX, encoding='utf-8').read()
        old = re.search(
            r"near-one block, \$10\$ checks; and the middle-interval "
            r"derivative and\s+second-derivative certificates\.", tex)
        if not old:
            print("ANCHOR NOT FOUND - patch by hand")
            return 1
        new = ("near-one block, $10$ checks; " + sentence)
        tex = tex[:old.start()] + new + tex[old.end():]
        open(TEX, 'w', encoding='utf-8').write(tex)
        print("\napplied to main.tex - recompile twice")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
