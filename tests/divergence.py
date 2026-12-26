#!/usr/bin/env python3
"""Two-individual divergence verification for vector_mind (CPU build).

Protocol (strict variable control):
  1. One initialized snapshot is created per seed and copied verbatim to two
     individuals A and B (byte-identical starting state, verified by cmp).
  2. A and B receive DIFFERENT, EQUAL-LENGTH experience sequences (5 tokens
     each) -> same globalTick count, no tieJitter confound.
  3. Both then receive the SAME test input "记忆" three times, one token per
     run, A and B advanced in lockstep; each repetition compares A vs B on
     both inner top-5 and out top-3.
  4. Control: two same-seed individuals with IDENTICAL experiences produce
     byte-identical output. Baseline: untouched same-seed individuals respond
     identically to the test input (top-5 and out_top identical).
  5. Optional --reflect-scale F propagates to every run for the reflex-arc
     comparison (default 1.0).
"""
import argparse
import os
import re
import shutil
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "vector_mind")

EXP_A = "我 好 记忆 性格 等待"
EXP_B = "不 你 输入 不 好"
TEST = "记忆"
SEEDS = [1, 42, 20250101]

TOKEN_RE = re.compile(
    r'token#(\d+) "(.*?)" inner_act=([0-9.]+) energy=([0-9.]+) entry_act=([0-9.]+) '
    r'top_inner=\[([^\]]*)\] top_entry=\[([^\]]*)\] dup=(\d+) min_gap=([0-9.eE+-]+) '
    r'out_top=\[([^\]]*)\] out_dup=(\d+) out_gap=([0-9.eE+-]+)'
    r'(?: emo=\[([^\]]*)\])?'
)


def parse(out):
    rows = []
    for line in out.splitlines():
        m = TOKEN_RE.search(line)
        if not m:
            continue
        def pairs(s):
            res = []
            for item in s.split(", "):
                if item:
                    idx, val = item.split(":")
                    res.append((int(idx), float(val)))
            return res
        rows.append({
            "inner_act": float(m.group(3)), "energy": float(m.group(4)),
            "top": pairs(m.group(6)), "out_top": pairs(m.group(10)),
            "emo": m.group(12) or "",
        })
    return rows


def overlap(a, b):
    return len({i for i, _ in a} & {i for i, _ in b})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reflect-scale", type=float, default=None)
    args = ap.parse_args()
    common = [] if args.reflect_scale is None else ["--reflect-scale", str(args.reflect_scale)]

    def run(extra, stdin_text):
        p = subprocess.run([BIN] + common + extra, input=stdin_text, text=True,
                           capture_output=True, check=False)
        if p.returncode != 0:
            raise RuntimeError("run failed: %s\n%s" % (" ".join(extra), p.stderr))
        return p.stdout

    print("binary:", BIN, "reflect_scale:", "binary default" if args.reflect_scale is None else args.reflect_scale)
    print("A experience:", EXP_A)
    print("B experience:", EXP_B)
    print("test input  :", TEST, "(x3 per individual, compared A-vs-B per repetition)")
    print()

    control_ok = True
    for seed in SEEDS:
        o1 = run(["--seed", str(seed), "--steps-per-token", "8"], EXP_A + "\n" + TEST + "\n")
        o2 = run(["--seed", str(seed), "--steps-per-token", "8"], EXP_A + "\n" + TEST + "\n")
        same = o1 == o2
        control_ok &= same
        print("control seed=%-9d identical_experience_identical_output=%s" % (seed, same))

    print()
    print("%-10s | %-9s | %-9s | %-10s | %-10s | %-10s | %s" % (
        "seed", "overlap", "out_ovlp", "inner_d[0]", "inner_d[2]", "energy_d[0]", "distinct"))
    print("-" * 100)

    all_distinct = True
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, "base.bin")
            run(["--seed", str(seed), "--state", base, "--steps-per-token", "8", "--quiet"], "x\n")
            stateA = os.path.join(tmp, "A.bin")
            stateB = os.path.join(tmp, "B.bin")
            shutil.copyfile(base, stateA)
            shutil.copyfile(base, stateB)
            identical_start = open(stateA, "rb").read() == open(stateB, "rb").read()

            run(["--state", stateA, "--steps-per-token", "8"], EXP_A + "\n")
            run(["--state", stateB, "--steps-per-token", "8"], EXP_B + "\n")
            differ = open(stateA, "rb").read() != open(stateB, "rb").read()

            rep_overlaps, rep_out_overlaps = [], []
            inner_d, energy_d, gapd = [], [], []
            for rep in range(3):
                outa = run(["--state", stateA, "--steps-per-token", "8"], TEST + "\n")
                outb = run(["--state", stateB, "--steps-per-token", "8"], TEST + "\n")
                ta, tb = parse(outa)[-1], parse(outb)[-1]
                rep_overlaps.append(overlap(ta["top"], tb["top"]))
                rep_out_overlaps.append(overlap(ta["out_top"], tb["out_top"]))
                inner_d.append(abs(ta["inner_act"] - tb["inner_act"]))
                energy_d.append(abs(ta["energy"] - tb["energy"]))
                for (_, va), (_, vb) in zip(ta["top"], tb["top"]):
                    gapd.append(abs(va - vb))
            distinct_every = (all(o < 5 for o in rep_overlaps) and
                              all(o < 3 for o in rep_out_overlaps) and
                              all(d > 1e-6 for d in inner_d))
            all_distinct &= distinct_every
            print("%-10d | %-9s | %-9s | %-10.4f | %-10.4f | %-10.4f | %s" % (
                seed, "/".join(str(o) for o in rep_overlaps),
                "/".join(str(o) for o in rep_out_overlaps),
                inner_d[0], inner_d[2], energy_d[0], distinct_every))
            print("  identical_start=%s  snapshots_differ_after_experience=%s" % (identical_start, differ))
            print("  per-rep inner_d: %s" % ["%.4f" % d for d in inner_d])
            print("  per-rep energy_d: %s" % ["%.4f" % d for d in energy_d])
            print("  per-rep out_overlap: %s  inner_overlap: %s  max_top_value_gap=%.5f" % (
                rep_out_overlaps, rep_overlaps, max(gapd)))

    print()
    for seed in SEEDS:
        o1 = run(["--seed", str(seed), "--steps-per-token", "8"], TEST + "\n")
        o2 = run(["--seed", str(seed), "--steps-per-token", "8"], TEST + "\n")
        r1, r2 = parse(o1)[0], parse(o2)[0]
        print("baseline(no experience) seed=%-9d overlap=%d/5 out_overlap=%d/3 inner_act=%.4f energy=%.4f same=%s" % (
            seed, overlap(r1["top"], r2["top"]), overlap(r1["out_top"], r2["out_top"]),
            r1["inner_act"], r1["energy"], o1 == o2))
    print()
    print("control_all_identical:", control_ok)
    print("distinct_every_rep_all_seeds:", all_distinct)


if __name__ == "__main__":
    main()
