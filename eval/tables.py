"""Markdown tables from the S5.2 measurement output (eval/run_measure.sh).

    python3 eval/tables.py <out-dir> bytes|time|wake|check
"""
import collections
import glob
import os
import statistics
import sys

OUT, WHAT = sys.argv[1], sys.argv[2]
POL = ["serial", "threads", "batch", "tt-threaded", "tt-hooks"]


def rows(prefix, files):
    for f in files:
        for line in open(f):
            if line.startswith(prefix + "\t") and not line.startswith(prefix + "\tpath"):
                yield line.rstrip("\n").split("\t")[1:]


def order(files):
    seen = []
    for r in rows(WHAT.upper(), files):
        if (r[0], r[1]) not in seen:
            seen.append((r[0], r[1]))
    return seen


def fmt(x):
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


if WHAT == "bytes":
    files = [os.path.join(OUT, f"bytes_{a}.txt") for a in ("poly", "tt")]
    d = {(r[0], r[1], r[2]): (int(r[3]), int(r[4])) for r in rows("BYTES", files)}
    print("| Path | Mesh | " + " | ".join(POL[1:]) + " |")
    print("|---|---|" + "---:|" * 4)
    for p, m in order(files):
        cells = []
        for q in POL[1:]:
            b, s = d.get((p, m, q), (None, 0))
            cells.append("?" if b is None else (f"{b} (±{s})" if s else str(b)))
        ser = d.get((p, m, "serial"), (0, 0))[0]
        print(f"| `{p}` | {m}² | " + " | ".join(cells) + " |" + ("" if ser == 0 else f" serial {ser}"))
elif WHAT == "time":
    files = sorted(glob.glob(os.path.join(OUT, "time_*_[0-9].txt")))
    mins = collections.defaultdict(list)
    for r in rows("TIME", files):
        mins[(r[0], r[1], r[2])].append(float(r[3]))
    print("| Path | Mesh | " + " | ".join(POL) + " | tt-hooks / batch | tt-threaded / threads |")
    print("|---|---|" + "---:|" * 7)
    for p, m in order(files):
        cells, med = [], {}
        for q in POL:
            v = mins.get((p, m, q), [])
            if not v:
                cells.append("?")
                continue
            med[q] = statistics.median(v)
            cells.append(f"{fmt(med[q])} ({fmt(min(v))}–{fmt(max(v))})")
        r1 = med.get("tt-hooks", 0) / med["batch"] if "batch" in med else float("nan")
        r2 = med.get("tt-threaded", 0) / med["threads"] if "threads" in med else float("nan")
        print(f"| `{p}` | {m}² | " + " | ".join(cells) + f" | {r1:.2f} | {r2:.2f} |")
elif WHAT == "wake":
    files = [os.path.join(OUT, f"wake_{a}.txt") for a in ("poly", "tt")]
    d = {(r[0], r[1], r[2]): r[3:] for r in rows("WAKE", files)}
    print("| Path | Mesh | " + " | ".join(f"{q} µs / CPU÷wall" for q in POL) + " |")
    print("|---|---|" + "---:|" * 5)
    for p, m in order(files):
        cells = []
        for q in POL:
            v = d.get((p, m, q))
            cells.append("?" if v is None else f"{fmt(float(v[0]))} / {float(v[2]):.2f}")
        print(f"| `{p}` | {m}² | " + " | ".join(cells) + " |")
    idle = collections.defaultdict(list)
    for (p, m, q), v in d.items():
        idle[q].append(float(v[3]))
    print()
    for q in POL:
        if idle[q]:
            print(f"idle CPU ms over 1 s after the last call, {q}: median "
                  f"{statistics.median(idle[q]):.2f}, max {max(idle[q]):.2f}")
elif WHAT == "check":
    files = [os.path.join(OUT, f"check_{a}.txt") for a in ("poly", "tt")]
    d = {(r[0], r[1], r[2]): r[3:] for r in rows("CHECK", files)}
    sp = {(r[0], r[1]): r[5] for r in rows("CHECK", files[:1]) if r[2] == "serial"}
    st = {(r[0], r[1]): r[5] for r in rows("CHECK", files[1:]) if r[2] == "serial"}
    print("serial results equal across the two processes:", sp == st)
    pairs = [("tt-threaded", "threads"), ("tt-hooks", "batch")]
    bad = 0
    for p, m in order(files):
        for a, b in pairs:
            x, y = d.get((p, m, a)), d.get((p, m, b))
            if x is None or y is None or x[2] != y[2]:
                bad += 1
                print(f"DIFF {p} {m} {a} vs {b}: {x} {y}")
    n = len(order(files))
    print(f"{n} path-mesh rows, {2 * n} pairs, {bad} differ")
    for p, m in order(files):
        for q in POL[1:]:
            v = d.get((p, m, q))
            if v and v[0] != "true":
                print(f"not bitwise to serial: {p} {m} {q} relerr {float(v[1]):.2g}")
