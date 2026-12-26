#!/usr/bin/env python3
# Test synonym similarity: same initial state, inject one word, compare
# inner top-k overlap and full inner activation cosine against random pairs.
import collections, math, os, random, re, subprocess, tempfile, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, 'build', 'vector_mind')
WV = os.path.join(ROOT, 'data', 'word_vectors.tsv')
SYN = os.path.join(ROOT, 'tests', 'synonyms.tsv')
CORPUS = os.path.join(ROOT, 'data', 'corpus_tokens.txt')

def run_inner(word, seed=20250101):
    f = tempfile.mktemp()
    subprocess.run([BIN, '--word-vectors', WV, '--seed', str(seed),
                    '--steps-per-token', '8', '--dump-inner', f, '--quiet'],
                   input=word + '\n', text=True, capture_output=True, check=True)
    lines = open(f, encoding='utf-8').read().splitlines()
    os.remove(f)
    return [float(x) for x in lines[1].split()]

def cos(a, b):
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb + 1e-12)

pairs = [l.rstrip('\n').split('\t') for l in open(SYN, encoding='utf-8') if l.strip()]
syn = [cos(run_inner(a), run_inner(b)) for a, b in pairs]
cnt = collections.Counter(t for l in open(CORPUS, encoding='utf-8') for t in l.split())
words = [w for w, c in cnt.items() if c >= 3 and any('\u4e00' <= ch <= '\u9fff' for ch in w)]
random.seed(7)
rand = [cos(run_inner(a), run_inner(b)) for a, b in (random.sample(words, 2) for _ in range(100))]
rs = sorted(rand)
print('syn_pairs', len(pairs), 'syn_mean=%.4f' % (sum(syn) / len(syn)), 'syn_median=%.4f' % sorted(syn)[len(syn) // 2])
print('rand_pairs', len(rand), 'rand_mean=%.4f' % (sum(rand) / len(rand)), 'rand_p95=%.4f' % rs[int(len(rs) * 0.95)])
for (a, b), c in zip(pairs, syn):
    print('%s\t%s\t%.4f' % (a, b, c))
