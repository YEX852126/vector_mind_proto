#!/usr/bin/env python3
"""Build word vectors from corpus token co-occurrence (stdlib only).

Reads data/corpus_tokens.txt (one sentence per line, space-separated tokens),
counts co-occurrence in a +/-5 token window, builds a per-word context vector,
projects it deterministically (hash-seeded sparse random projection) to 32
dimensions, normalizes, and writes data/word_vectors.tsv as:

    word<TAB>v0<TAB>v1<TAB>...<TAB>v31

Only CJK tokens with count >= --min-count are kept. Deterministic: same seed
and same corpus reproduce the same file.
"""
import argparse
import collections
import hashlib
import math
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIM = 32
PROJ_NNZ = 8
WINDOW = 5


def fnv1a(s):
    h = 0xCBF29CE484222325
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def is_cjk(w):
    return any("\u4e00" <= ch <= "\u9fff" for ch in w)


def build(corpus_path, min_count, seed):
    lines = [l.split() for l in open(corpus_path, encoding="utf-8") if l.strip()]
    cnt = collections.Counter(t for l in lines for t in l)
    vocab = sorted(w for w, c in cnt.items() if c >= min_count and is_cjk(w))
    vset = set(vocab)

    co = collections.defaultdict(collections.Counter)
    for l in lines:
        toks = [t for t in l if t in vset]
        for i, w in enumerate(toks):
            for j in range(max(0, i - WINDOW), min(len(toks), i + WINDOW + 1)):
                if j != i:
                    co[w][toks[j]] += 1

    proj = {}
    for w in vocab:
        rng = random.Random(fnv1a(w))
        dims = rng.sample(range(DIM), PROJ_NNZ)
        proj[w] = [(d, 1.0 if rng.random() < 0.5 else -1.0) for d in dims]

    vecs = {}
    for w in vocab:
        cv = co.get(w)
        v = [0.0] * DIM
        if cv:
            norm = math.sqrt(sum(c * c for c in cv.values()))
            for cw, c in cv.items():
                for d, s in proj.get(cw, []):
                    v[d] += s * c / norm
            n = math.sqrt(sum(x * x for x in v))
            if n > 1e-9:
                v = [x / n for x in v]
        vecs[w] = v
    return vocab, vecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join(ROOT, "data", "corpus_tokens.txt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "word_vectors.tsv"))
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20250101)
    args = ap.parse_args()
    vocab, vecs = build(args.corpus, args.min_count, args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for w in vocab:
            f.write(w + "\t" + "\t".join("%.6f" % x for x in vecs[w]) + "\n")
    print("wrote %d vectors to %s" % (len(vocab), args.out))


if __name__ == "__main__":
    main()
