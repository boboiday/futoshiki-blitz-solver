#!/usr/bin/env python3
"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles (Latin square + neighbour inequality
clues, unique solution) and writes each completed grid.

Method: every cell carries a bitmask of candidate values (bit v set means
value v is still possible).  A work-queue propagates deductions until a
fixed point:

* a cell reduced to one candidate removes that value from its row/column
  peers;
* for an inequality a < b, a keeps only values below max(b) and b keeps
  only values above min(a) -- this cascades through empty cells, so chains
  of inequalities tighten bounds across the grid;
* hidden singles: a value that fits in exactly one cell of a row/column is
  placed there (and a value that fits nowhere proves the branch dead).

Search branches on the cell with the fewest remaining candidates (MRV),
breaking ties toward the cell carrying the most inequality clues, with an
activity bump for cells whose subtrees keep failing -- measured far better
than plain MRV on sparse, inequality-heavy grids.  Hidden-single scans
touch only rows/columns whose cells changed since the last scan.  Static
structure (peers, units, bound masks) is cached per board size across the
batch, input is parsed in one pass, and the hot loops bind locals
aggressively: grading ranks CPU time, so startup and parsing count too.

Protocol: the single file in /input (<id>.in) is solved into
/output/<id>.out; with no file there, stdin is read and stdout written.
"""

import os
import sys

# Per-size static structure: (peers, units, unit_of, full_mask, below, above).
# unit_of[x] = (row unit index, column unit index) for dirty-unit tracking.
# below[v] = mask of values < v, above[v] = mask of values > v.
_STATIC = {}

_DIGITS = " 12345678"


def _static(n):
    """Peers/units/bound masks for an n x n board, built once per size."""
    got = _STATIC.get(n)
    if got is not None:
        return got
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(tuple(ps))
    units = [tuple(r * n + c for c in range(n)) for r in range(n)]
    units += [tuple(r * n + c for r in range(n)) for c in range(n)]
    unit_of = [(r, n + c) for r in range(n) for c in range(n)]
    full = (1 << (n + 1)) - 2  # bits 1..n
    below = [0] * (n + 2)
    above = [0] * (n + 2)
    for v in range(1, n + 1):
        below[v] = (1 << v) - 2
        above[v] = full & ~((1 << (v + 1)) - 1)
    got = (peers, units, unit_of, full, below, above)
    _STATIC[n] = got
    return got


def _propagate(dom, peers, less, greater, units, unit_of, full,
               below, above, stack):
    """Drive domains to a fixed point; False if the branch is contradictory.

    `stack` holds cells whose domain just shrank (all cells at the root,
    the single branched cell below it).  `less[x]` lists cells that must be
    greater than x, `greater[x]` cells that must be smaller.
    """
    inq = bytearray(len(dom))
    dirty = bytearray(len(units))
    for x in stack:
        inq[x] = 1
    while True:
        while stack:
            x = stack.pop()
            inq[x] = 0
            ru, cu = unit_of[x]
            dirty[ru] = 1
            dirty[cu] = 1
            d = dom[x]
            if d == 0:
                return False
            if d & (d - 1) == 0:
                # Singleton: its value leaves every peer.
                for p in peers[x]:
                    dp = dom[p]
                    if dp & d:
                        dp &= ~d
                        if dp == 0:
                            return False
                        dom[p] = dp
                        if not inq[p]:
                            inq[p] = 1
                            stack.append(p)
            # Inequality bounds through this cell, filled or not.
            lx = less[x]
            if lx:
                keep = above[(d & -d).bit_length() - 1]  # > min(x)
                for b in lx:
                    db = dom[b]
                    nb = db & keep
                    if nb != db:
                        if nb == 0:
                            return False
                        dom[b] = nb
                        if not inq[b]:
                            inq[b] = 1
                            stack.append(b)
            gx = greater[x]
            if gx:
                keep = below[d.bit_length() - 1]  # < max(x)
                for a in gx:
                    da = dom[a]
                    na = da & keep
                    if na != da:
                        if na == 0:
                            return False
                        dom[a] = na
                        if not inq[a]:
                            inq[a] = 1
                            stack.append(a)
        # Queue drained: hidden singles, but only in units that changed
        # since their last scan (the parent state was already a fixed
        # point, so untouched units cannot hide a new single).
        progress = False
        for ui, unit in enumerate(units):
            if not dirty[ui]:
                continue
            dirty[ui] = 0
            once = 0
            twice = 0
            sing = 0
            for c in unit:
                d = dom[c]
                twice |= once & d
                once |= d
                if d & (d - 1) == 0:
                    sing |= d
            if once != full:
                return False  # some value fits nowhere in this unit
            targets = once & ~twice & ~sing
            if targets:
                for c in unit:
                    hit = dom[c] & targets
                    if hit:
                        if hit & (hit - 1):
                            return False  # two values forced into one cell
                        dom[c] = hit
                        if not inq[c]:
                            inq[c] = 1
                            stack.append(c)
                        progress = True
        if not progress:
            return True


def _search(dom, peers, less, greater, units, unit_of, full,
            below, above, deg, stack):
    """Propagate, then branch MRV-first; returns solved domains or None.

    Ties in candidate count go to the cell with the highest `deg`: its
    inequality-clue count, raised by 4 every time a subtree under it fails
    (activity weighting -- cells that keep killing branches get branched
    on earlier).  This prunes far more of the tree on inequality-heavy
    grids than plain MRV.  Values are tried in ascending order (measured
    best of the simple orderings once the degree tie-break is in).
    """
    if not _propagate(dom, peers, less, greater, units, unit_of, full,
                      below, above, stack):
        return None
    best = -1
    best_key = None
    for i, d in enumerate(dom):
        if d & (d - 1):
            key = (d.bit_count(), -deg[i])
            if best_key is None or key < best_key:
                best = i
                best_key = key
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = d & -d
        d ^= bit
        child = dom[:]
        child[best] = bit
        solved = _search(child, peers, less, greater, units, unit_of, full,
                         below, above, deg, [best])
        if solved is not None:
            return solved
        deg[best] += 4  # activity: this cell's subtree keeps failing
    return None


def solve_puzzle(n, givens, inequalities):
    """Solve one puzzle; givens is a flat list (0 = empty).

    inequalities is a flat list of cell-index pairs (smaller, larger).
    Returns the flat list of solved values.
    """
    peers, units, unit_of, full, below, above = _static(n)
    cells = n * n
    dom = [full] * cells
    for i, v in enumerate(givens):
        if v:
            dom[i] = 1 << v
    less = [[] for _ in range(cells)]
    greater = [[] for _ in range(cells)]
    for a, b in inequalities:
        less[a].append(b)
        greater[b].append(a)
    deg = [len(less[i]) + len(greater[i]) for i in range(cells)]
    solved = _search(dom, peers, less, greater, units, unit_of, full,
                     below, above, deg, list(range(cells)))
    return [d.bit_length() - 1 for d in solved]


def solve_batch(data):
    """Parse the whole input at once and render all solution grids."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    lines = []
    append = lines.append
    digits = _DIGITS
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        cells = n * n
        givens = nums[pos:pos + cells]
        pos += cells
        inequalities = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            inequalities.append((r1 * n + c1, r2 * n + c2))
        values = solve_puzzle(n, givens, inequalities)
        for r in range(n):
            row = values[r * n:(r + 1) * n]
            append(" ".join(digits[v] for v in row))
    return "\n".join(lines) + "\n"


def main():
    out_path = None
    data = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    # Grading drops exactly one <id>.in in /input; answer /output/<id>.out.
    name = None
    for candidate in names:
        if candidate.endswith(".in"):
            name = candidate
            break
    if name is None and names:
        name = names[0]
    if name is not None:
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        stem = name[:-3] if name.endswith(".in") else name
        out_path = "/output/" + stem + ".out"
    else:
        data = sys.stdin.buffer.read()
    text = solve_batch(data)
    if out_path is not None:
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
