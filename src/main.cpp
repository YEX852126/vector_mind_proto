// vector_mind: persistent vector individual prototype (CPU only, C++17).
//
// Design notes (intentional):
//  - The entry layer (default 256 units) is a WIDE SENSORY BOUNDARY: each
//    token applies a fixed perturbation pattern to a few entry units; their
//    activation lingers and decays, and later tokens add onto it.
//  - The built-in vocabulary is ONLY A TEMPORARY ROUTER (a convenience
//    mapping from a few words to entry patterns). Unknown tokens are
//    hashed into the same entry layer. It is not a lexicon or a parser.
//  - The interior (default 2048 units) IS NOT TEXT STORAGE. Each unit holds a
//    32-d float vector, an activation scalar, decay/restore parameters,
//    and sparse plastic outgoing edges. Nothing in the interior is decoded
//    back to words; printed summaries are only a boundary projection.
//  - No third-party libraries and no GPU. State persists across runs only
//    through an explicit --state=PATH snapshot (fixed binary layout, CRC32).
//  - Sizes (entry/inner/dim/group/out-degree/top-K) are runtime-configurable;
//    defaults preserve the original prototype dimensions.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <utility>
#include <fstream>
#include <unordered_map>
#include <vector>
#include "webui_page.h"

namespace {

struct Config {
    int entryCount = 256;
    int innerCount = 2048;
    int dim = 32;
    int innerOutDegree = 10;
    int entryOutDegree = 8;
    int groupCount = 64;
    int topK = 128;
    bool simIncremental = true;  // false = original full-refresh policy
    float simEps = 1.0e-4f;      // per-unit change threshold for incremental refresh
    int simRefreshInterval = 4;  // full refresh every N global ticks
    // Output boundary layer (spinal / motor edge).
    int outCount = 256;
    int outTopK = 8;
    int outFanout = 256;
    int reflectDegree = 4;
    float reflectScale = 0.45f;  // 0 disables the entry->out reflex arc
    // Emotion direction zone + fatigue (homeostatic) parameters.
    int emotionZone = 32;         // 0 disables emotion readings and fatigue
    int emotionDirs = 8;
    int emotionSparsity = 12;
    float emotionDrift = 0.0f;    // reserved; static directions in this version
    float fatigueEma = 0.01f;
    float fatigueGain = 10.0f;
    // Need / deprivation signal.
    float needRise = 0.002f;   // per idle tick, d += needRise * (1 - d)
    float needDecay = 0.05f;   // per input tick, d *= (1 - needDecay * min(1, x_t / xRef))
    float needGain = 0.5f;     // d modulates entry injection only
    float needXRef = 0.05f;    // input energy reference for satisfaction speed
    int entryTopK = 32;        // word-vector -> entry units used (semantic router)
    float entryPower = 2.0f;   // cosine weight exponent
    float entryScale = 0.95f;  // max activation amplitude for top aligned unit
    int groupSize() const { return innerCount / groupCount; }
    int outGroupCount() const { return outCount >= 8 ? 8 : outCount; }
    int outGroupSize() const { return outCount / outGroupCount(); }
};

constexpr int kClusterCount = 8;
constexpr float kClusterNoise = 0.04f;

constexpr float kEntryMaxAct = 2.0f;  // hard limit at the entry boundary
constexpr float kSoftSat = 0.2f;      // soft saturation x / (0.2 + x)
constexpr float kGain = 0.9f;
constexpr float kThreshold = 0.02f;
constexpr float kLateral = 0.4f;      // group-relative lateral inhibition

// Cached edge similarity refresh policy.
// (interval is runtime-configurable via --sim-refresh-interval; default 4)

// Tiny deterministic tie-break jitter and top-5 duplicate-gap threshold.
constexpr float kTieEps = 1.0e-3f;
constexpr float kTopGapEps = 1.0e-4f;

constexpr float kLrPlusInner = 0.02f;
constexpr float kLrPlusEntry = 0.008f;
constexpr float kLrMinus = 0.0008f;
constexpr const char* kEmotionNames[8] = {"平静", "警觉", "兴奋", "低落", "亲近", "回避", "疲惫", "好奇"};

// Deterministic 64-bit SplitMix RNG (reproducible across platforms).
struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    }
    int below(int n) {
        return static_cast<int>(next() % static_cast<std::uint64_t>(n));
    }
};

struct Edge {
    std::uint32_t to;
    float w;
    float sim = 0.5f;  // cached 0.5 + 0.5*cos(v_src, v_dst), non-negative
};

struct Unit {
    std::vector<float> v;       // current vector state (dim)
    std::vector<float> base;    // fixed baseline orientation (dim)
    float act = 0.0f;           // activation scalar
    float decay = 0.9f;         // activation decay per tick
    float restore = 0.98f;      // vector retention per tick
    std::vector<Edge> out;      // sparse plastic outgoing edges

    explicit Unit(int dim = 0) : v(static_cast<std::size_t>(dim), 0.0f),
                                 base(static_cast<std::size_t>(dim), 0.0f) {}
};

void normalizeVec(std::vector<float>& v, const std::vector<float>& fallback) {
    double sum = 0.0;
    for (float x : v) sum += static_cast<double>(x) * static_cast<double>(x);
    if (sum < 1e-12) {
        v = fallback;
        return;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(sum));
    for (float& x : v) x *= inv;
}
// Word vector table: word -> 32-d unit vector, loaded from a TSV file.
// Runtime input only; not stored in the state snapshot.
struct WordVectors {
    std::vector<std::string> words;
    std::vector<std::vector<float>> vecs;
    std::unordered_map<std::string, std::size_t> index;

    bool load(const std::string& path, int dim, std::string& err) {
        std::ifstream in(path);
        if (!in) { err = "cannot open word vectors '" + path + "'"; return false; }
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string w;
            if (!(iss >> w)) continue;
            std::vector<float> v(static_cast<std::size_t>(dim), 0.0f);
            for (int d = 0; d < dim; ++d) {
                float x = 0.0f;
                if (!(iss >> x)) { err = "word vectors '" + path + "': word '" + w + "' has fewer than " + std::to_string(dim) + " values"; return false; }
                v[static_cast<std::size_t>(d)] = x;
            }
            index.emplace(w, words.size());
            words.push_back(w);
            vecs.push_back(std::move(v));
        }
        if (words.empty()) { err = "word vectors '" + path + "': no entries"; return false; }
        return true;
    }
    const std::vector<float>* find(const std::string& w) const {
        auto it = index.find(w);
        if (it == index.end()) return nullptr;
        return &vecs[it->second];
    }
};



float cosSim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    for (std::size_t d = 0; d < a.size(); ++d) {
        dot += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    }
    float c = static_cast<float>(dot);
    if (c < -1.0f) c = -1.0f;
    if (c > 1.0f) c = 1.0f;
    return 0.5f + 0.5f * c;
}

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Tiny deterministic perturbation to break exact ties without favouring low ids.
float tieJitter(int unit, std::uint64_t tickNo) {
    const std::uint64_t h = mix64(static_cast<std::uint64_t>(unit) * 0x9E3779B97F4A7C15ULL +
                                  tickNo * 0xBF58476D1CE4E5B9ULL);
    const float u = static_cast<float>((h >> 40) & 0xFFFFFFULL) / static_cast<float>(1u << 24);
    return kTieEps * (2.0f * u - 1.0f);
}

struct State {
    struct InEdge {
        std::uint32_t src;
        std::uint32_t edgeIdx;
    };

    Config cfg;
    std::vector<Unit> entry;
    std::vector<Unit> inner;
    std::vector<Unit> out;  // output boundary layer (slots)
    // Reflex arc: entry i has reflectDegree edges to out targets, flat by entry.
    std::vector<Edge> reflect;
    // Cortical convergence: out o gathers outFanout edges from inner targets,
    // flat by out: outConv[o * outFanout + k].to = inner index.
    std::vector<Edge> outConv;
    std::vector<std::vector<InEdge>> reflectIncoming;  // by out target
    std::vector<float> emotionDirs;  // [emotionDirs * emotionZone] f32, static
    const WordVectors* wordVectors = nullptr;  // optional runtime word-vector table
    double eMa = 0.0;                // fatigue EMA of outMeanAct
    double need = 0.0;               // need / deprivation level in [0, 1]
    std::uint64_t seed = 0;
    std::uint64_t globalTick = 0;
    std::uint64_t tokenCount = 0;
    std::vector<float> scratchActPrev;
    std::vector<float> scratchInp;
    std::vector<float> scratchCand;
    std::vector<float> scratchNext;
    std::vector<float> scratchGroupMax;
    std::vector<float> scratchEntryActPrev;
    std::vector<std::uint8_t> scratchDirtyInner;
    std::vector<std::uint8_t> scratchDirtyEntry;
    std::vector<std::uint8_t> scratchDirtyOut;
    std::vector<float> scratchOutInp;
    std::vector<float> scratchOutCand;
    std::vector<float> scratchOutNext;
    std::vector<float> scratchOutGroupMax;
    std::vector<float> scratchOutActPrev;
    std::vector<std::vector<InEdge>> incomingInner;
    std::vector<std::vector<InEdge>> incomingEntry;
    std::uint64_t lastFullRefreshCount = 0;
    std::uint64_t lastDirtyRefreshCount = 0;
    std::uint64_t lastDirtyUnits = 0;

    void refreshSims() {
        for (Unit& u : inner) {
            for (Edge& e : u.out) e.sim = cosSim(u.v, inner[e.to].v);
        }
        for (Unit& u : entry) {
            for (Edge& e : u.out) e.sim = cosSim(u.v, inner[e.to].v);
        }
        for (int i = 0; i < cfg.entryCount; ++i) {
            Unit& eu = entry[static_cast<std::size_t>(i)];
            for (int k = 0; k < cfg.reflectDegree; ++k) {
                Edge& e = reflect[static_cast<std::size_t>(i) * cfg.reflectDegree + k];
                e.sim = cosSim(eu.v, out[e.to].v);
            }
        }
        for (int o = 0; o < cfg.outCount; ++o) {
            Unit& u = out[static_cast<std::size_t>(o)];
            for (int k = 0; k < cfg.outFanout; ++k) {
                Edge& e = outConv[static_cast<std::size_t>(o) * cfg.outFanout + k];
                e.sim = cosSim(inner[e.to].v, u.v);
            }
        }
    }

    // Rebuild incoming-edge indexes from the current out edges (used after
    // construction and after loading a snapshot over a random topology).
    void buildIncoming() {
        incomingInner.assign(static_cast<std::size_t>(cfg.innerCount), {});
        incomingEntry.assign(static_cast<std::size_t>(cfg.innerCount), {});
        for (int i = 0; i < cfg.innerCount; ++i) {
            const Unit& u = inner[static_cast<std::size_t>(i)];
            for (std::size_t k = 0; k < u.out.size(); ++k) {
                incomingInner[u.out[k].to].push_back(
                    InEdge{static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(k)});
            }
        }
        for (int i = 0; i < cfg.entryCount; ++i) {
            const Unit& u = entry[static_cast<std::size_t>(i)];
            for (std::size_t k = 0; k < u.out.size(); ++k) {
                incomingEntry[u.out[k].to].push_back(
                    InEdge{static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(k)});
            }
        }
        // Reflex edges: group by out target; each entry has reflectDegree edges.
        reflectIncoming.assign(static_cast<std::size_t>(cfg.outCount), {});
        for (int i = 0; i < cfg.entryCount; ++i) {
            for (int k = 0; k < cfg.reflectDegree; ++k) {
                const std::size_t idx = static_cast<std::size_t>(i) * cfg.reflectDegree + k;
                reflectIncoming[reflect[idx].to].push_back(
                    InEdge{static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(k)});
            }
        }
    }

    // Incremental refresh: only edges touching dirty units are recomputed.
    // v of a unit changes only through injection/restore; act changes do not
    // enter the cached cosine directly, but act deltas are still tracked so
    // the policy matches the full mode's notion of change.
    void refreshDirtySims() {
        for (int j = 0; j < cfg.innerCount; ++j) {
            if (!scratchDirtyInner[static_cast<std::size_t>(j)]) continue;
            Unit& u = inner[static_cast<std::size_t>(j)];
            for (Edge& e : u.out) e.sim = cosSim(u.v, inner[e.to].v);
            for (const InEdge& ie : incomingInner[static_cast<std::size_t>(j)]) {
                Unit& src = inner[ie.src];
                Edge& e = src.out[ie.edgeIdx];
                e.sim = cosSim(src.v, u.v);
            }
            for (const InEdge& ie : incomingEntry[static_cast<std::size_t>(j)]) {
                Unit& src = entry[ie.src];
                Edge& e = src.out[ie.edgeIdx];
                e.sim = cosSim(src.v, u.v);
            }
        }
        for (int j = 0; j < cfg.entryCount; ++j) {
            if (!scratchDirtyEntry[static_cast<std::size_t>(j)]) continue;
            Unit& u = entry[static_cast<std::size_t>(j)];
            for (Edge& e : u.out) e.sim = cosSim(u.v, inner[e.to].v);
            for (int k = 0; k < cfg.reflectDegree; ++k) {
                Edge& e = reflect[static_cast<std::size_t>(j) * cfg.reflectDegree + k];
                e.sim = cosSim(u.v, out[e.to].v);
            }
        }
        // Out units: refresh reflex edges targeting a dirty out, and all
        // convergence edges owned by a dirty out or touching a dirty inner.
        for (int o = 0; o < cfg.outCount; ++o) {
            if (scratchDirtyOut[static_cast<std::size_t>(o)]) {
                Unit& u = out[static_cast<std::size_t>(o)];
                for (const InEdge& ie : reflectIncoming[static_cast<std::size_t>(o)]) {
                    Edge& e = reflect[static_cast<std::size_t>(ie.src) * cfg.reflectDegree + ie.edgeIdx];
                    e.sim = cosSim(entry[ie.src].v, u.v);
                }
                for (int k = 0; k < cfg.outFanout; ++k) {
                    Edge& e = outConv[static_cast<std::size_t>(o) * cfg.outFanout + k];
                    e.sim = cosSim(inner[e.to].v, u.v);
                }
            } else {
                Unit& u = out[static_cast<std::size_t>(o)];
                for (int k = 0; k < cfg.outFanout; ++k) {
                    Edge& e = outConv[static_cast<std::size_t>(o) * cfg.outFanout + k];
                    if (scratchDirtyInner[e.to]) e.sim = cosSim(inner[e.to].v, u.v);
                }
            }
        }
    }

    State(const Config& c, std::uint64_t seedValue)
        : cfg(c),
          entry(static_cast<std::size_t>(c.entryCount), Unit(c.dim)),
          inner(static_cast<std::size_t>(c.innerCount), Unit(c.dim)),
          out(static_cast<std::size_t>(c.outCount), Unit(c.dim)),
          seed(seedValue),
          scratchActPrev(static_cast<std::size_t>(c.innerCount), 0.0f),
          scratchInp(static_cast<std::size_t>(c.innerCount), 0.0f),
          scratchCand(static_cast<std::size_t>(c.innerCount), 0.0f),
          scratchNext(static_cast<std::size_t>(c.innerCount), 0.0f),
          scratchGroupMax(static_cast<std::size_t>(c.groupCount), 0.0f) {
        scratchEntryActPrev.assign(static_cast<std::size_t>(c.entryCount), 0.0f);
        scratchDirtyInner.assign(static_cast<std::size_t>(c.innerCount), 0);
        scratchDirtyEntry.assign(static_cast<std::size_t>(c.entryCount), 0);
        scratchDirtyOut.assign(static_cast<std::size_t>(c.outCount), 0);
        scratchOutInp.assign(static_cast<std::size_t>(c.outCount), 0.0f);
        scratchOutCand.assign(static_cast<std::size_t>(c.outCount), 0.0f);
        scratchOutNext.assign(static_cast<std::size_t>(c.outCount), 0.0f);
        scratchOutGroupMax.assign(static_cast<std::size_t>(c.outGroupCount()), 0.0f);
        scratchOutActPrev.assign(static_cast<std::size_t>(c.outCount), 0.0f);
        Rng rng(seedValue);
        const int dim = c.dim;

        // Eight near-orthogonal cluster bases (Gram-Schmidt in dim-d).
        std::vector<std::vector<float>> clusterBases(
            static_cast<std::size_t>(kClusterCount),
            std::vector<float>(static_cast<std::size_t>(dim), 0.0f));
        for (int cl = 0; cl < kClusterCount; ++cl) {
            std::vector<float> b(static_cast<std::size_t>(dim), 0.0f);
            for (;;) {
                for (int d = 0; d < dim; ++d) b[d] = rng.uniform(-1.0f, 1.0f);
                for (int p = 0; p < cl; ++p) {
                    double dot = 0.0;
                    for (int d = 0; d < dim; ++d) {
                        dot += static_cast<double>(b[d]) * static_cast<double>(clusterBases[p][d]);
                    }
                    const float f = static_cast<float>(dot);
                    for (int d = 0; d < dim; ++d) b[d] -= f * clusterBases[p][d];
                }
                double n2 = 0.0;
                for (int d = 0; d < dim; ++d) {
                    n2 += static_cast<double>(b[d]) * static_cast<double>(b[d]);
                }
                if (n2 > 1e-8) {
                    const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                    for (int d = 0; d < dim; ++d) clusterBases[cl][d] = b[d] * inv;
                    break;
                }
            }
        }

        auto initUnit = [&](Unit& u, int cluster, float decayLo, float decayHi,
                            float restoreLo, float restoreHi) {
            double n2 = 0.0;
            for (int d = 0; d < dim; ++d) {
                u.base[d] = clusterBases[cluster][d] + rng.uniform(-kClusterNoise, kClusterNoise);
                n2 += static_cast<double>(u.base[d]) * static_cast<double>(u.base[d]);
            }
            if (n2 < 1e-12) {
                for (int d = 0; d < dim; ++d) u.base[d] = clusterBases[cluster][d];
                n2 = 1.0;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(n2));
            for (int d = 0; d < dim; ++d) {
                u.base[d] *= inv;
                u.v[d] = u.base[d];
            }
            u.act = 0.0f;
            u.decay = rng.uniform(decayLo, decayHi);
            u.restore = rng.uniform(restoreLo, restoreHi);
        };

        for (int i = 0; i < c.entryCount; ++i) {
            initUnit(entry[i], i % kClusterCount, 0.93f, 0.97f, 0.95f, 0.99f);
        }
        for (int i = 0; i < c.innerCount; ++i) {
            initUnit(inner[i], i % kClusterCount, 0.88f, 0.94f, 0.97f, 0.995f);
        }

        // Interior sparse outgoing edges (default 10 per unit).
        std::vector<int> picked;
        for (int i = 0; i < c.innerCount; ++i) {
            Unit& u = inner[i];
            u.out.reserve(static_cast<std::size_t>(c.innerOutDegree));
            picked.assign(static_cast<std::size_t>(c.innerOutDegree), -1);
            int count = 0;
            while (count < c.innerOutDegree) {
                const int to = rng.below(c.innerCount);
                if (to == i) continue;
                bool dup = false;
                for (int k = 0; k < count; ++k) {
                    if (picked[static_cast<std::size_t>(k)] == to) { dup = true; break; }
                }
                if (dup) continue;
                picked[static_cast<std::size_t>(count++)] = to;
                u.out.push_back(Edge{static_cast<std::uint32_t>(to),
                                     rng.uniform(0.20f, 0.55f), 0.5f});
            }
        }

        // Sparse entry -> interior edges.
        for (int i = 0; i < c.entryCount; ++i) {
            Unit& u = entry[i];
            u.out.reserve(static_cast<std::size_t>(c.entryOutDegree));
            picked.assign(static_cast<std::size_t>(c.entryOutDegree), -1);
            int count = 0;
            while (count < c.entryOutDegree) {
                const int to = rng.below(c.innerCount);
                bool dup = false;
                for (int k = 0; k < count; ++k) {
                    if (picked[static_cast<std::size_t>(k)] == to) { dup = true; break; }
                }
                if (dup) continue;
                picked[static_cast<std::size_t>(count++)] = to;
                u.out.push_back(Edge{static_cast<std::uint32_t>(to),
                                     rng.uniform(0.25f, 0.60f), 0.5f});
            }
        }
        // Output boundary layer units, mirroring the interior unit structure.
        // Initialized after inner/entry edges so inner topology and RNG stream
        // for the existing layers are unchanged by adding the out layer.
        for (int i = 0; i < c.outCount; ++i) {
            initUnit(out[i], i % kClusterCount, 0.90f, 0.96f, 0.97f, 0.995f);
        }

        // Reflex arc: sparse entry -> out edges (low initial weight).
        reflect.resize(static_cast<std::size_t>(c.entryCount) * c.reflectDegree);
        for (int i = 0; i < c.entryCount; ++i) {
            picked.assign(static_cast<std::size_t>(c.reflectDegree), -1);
            int count = 0;
            while (count < c.reflectDegree) {
                const int to = rng.below(c.outCount);
                bool dup = false;
                for (int k = 0; k < count; ++k) {
                    if (picked[static_cast<std::size_t>(k)] == to) { dup = true; break; }
                }
                if (dup) continue;
                picked[static_cast<std::size_t>(count++)] = to;
                reflect[static_cast<std::size_t>(i) * c.reflectDegree + (count - 1)] =
                    Edge{static_cast<std::uint32_t>(to), rng.uniform(0.15f, 0.35f), 0.5f};
            }
        }

        // Cortical convergence: each out gathers outFanout random inner units.
        outConv.resize(static_cast<std::size_t>(c.outCount) * c.outFanout);
        for (int o = 0; o < c.outCount; ++o) {
            picked.assign(static_cast<std::size_t>(c.outFanout), -1);
            int count = 0;
            while (count < c.outFanout) {
                const int to = rng.below(c.innerCount);
                bool dup = false;
                for (int k = 0; k < count; ++k) {
                    if (picked[static_cast<std::size_t>(k)] == to) { dup = true; break; }
                }
                if (dup) continue;
                picked[static_cast<std::size_t>(count++)] = to;
                outConv[static_cast<std::size_t>(o) * c.outFanout + (count - 1)] =
                    Edge{static_cast<std::uint32_t>(to), rng.uniform(0.05f, 0.25f), 0.5f};
            }
        }
        refreshSims();
        buildIncoming();

        // Emotion directions: independent deterministic RNG stream, so
        // existing topology/weights are unaffected. Stored in snapshots;
        // never recomputed on load.
        if (c.emotionZone > 0) {
            Rng erng(mix64(seedValue ^ 0xA5A5A5A5A5A5A5A5ULL));
            emotionDirs.assign(static_cast<std::size_t>(c.emotionDirs) * static_cast<std::size_t>(c.emotionZone), 0.0f);
            std::vector<int> pick;
            for (int e = 0; e < c.emotionDirs; ++e) {
                pick.clear();
                for (int k = 0; k < c.emotionSparsity; ++k) {
                    int slot = erng.below(c.emotionZone);
                    bool dup = false;
                    for (int prev = 0; prev < k; ++prev) {
                        if (pick[static_cast<std::size_t>(prev)] == slot) { dup = true; break; }
                    }
                    while (dup) {
                        slot = (slot + 1) % c.emotionZone;
                        dup = false;
                        for (int prev = 0; prev < k; ++prev) {
                            if (pick[static_cast<std::size_t>(prev)] == slot) { dup = true; break; }
                        }
                    }
                    pick.push_back(slot);
                }
                double n2 = 0.0;
                for (int k = 0; k < c.emotionSparsity; ++k) {
                    const float amp = (erng.below(2) == 0) ? erng.uniform(0.25f, 1.0f)
                                                          : -erng.uniform(0.25f, 1.0f);
                    emotionDirs[static_cast<std::size_t>(e) * c.emotionZone + static_cast<std::size_t>(pick[k])] = amp;
                    n2 += static_cast<double>(amp) * static_cast<double>(amp);
                }
                if (n2 > 1e-12) {
                    const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                    for (int k = 0; k < c.emotionSparsity; ++k) {
                        emotionDirs[static_cast<std::size_t>(e) * c.emotionZone + static_cast<std::size_t>(pick[k])] *= inv;
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// WebUI: optional local read-only HTTP server (127.0.0.1 only, no deps).
// Enabled only with --webui; default off keeps behaviour byte-identical.
// ---------------------------------------------------------------------------
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>

namespace {

struct WebUI {
    int listenFd = -1;
    int port = 0;
    int every = 1;
    bool paused = false;
    std::uint64_t lastSampleTick = 0;
    std::vector<std::string> ring;  // JSON strings, up to 512 entries
    std::size_t ringCap = 512;
    std::uint64_t sampleCount = 0;

    ~WebUI() { close(); }

    void close() {
        if (listenFd >= 0) { ::close(listenFd); listenFd = -1; }
    }

    bool start(int p) {
        port = p;
        listenFd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (listenFd < 0) return false;
        int one = 1;
        ::setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<std::uint16_t>(port));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // 127.0.0.1 only
        if (::bind(listenFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(listenFd);
            listenFd = -1;
            return false;
        }
        if (::listen(listenFd, 16) != 0) {
            ::close(listenFd);
            listenFd = -1;
            return false;
        }
        return true;
    }

    void record(const std::string& json) {
        if (ring.size() >= ringCap) ring.erase(ring.begin());
        ring.push_back(json);
        ++sampleCount;
    }

    static std::string httpResponse(int code, const char* type, const std::string& body) {
        std::string r = "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK\r\n" : " Not Found\r\n");
        r += "Content-Type: ";
        r += type;
        r += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
        r += body;
        return r;
    }

    static void sendAll(int fd, const std::string& data) {
        std::size_t off = 0;
        while (off < data.size()) {
            const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
            if (n <= 0) break;
            off += static_cast<std::size_t>(n);
        }
    }

    // Poll once; serve all pending connections non-blocking. Returns true if a
    // pause/resume request was seen (the caller applies it to its own state).
    void poll(const State& s, const Config& cfg) {
        if (listenFd < 0) return;
        for (;;) {
            pollfd pfd{listenFd, POLLIN, 0};
            if (::poll(&pfd, 1, 0) <= 0 || !(pfd.revents & POLLIN)) break;
            const int cfd = ::accept4(listenFd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (cfd < 0) break;
            handle(cfd, s, cfg);
            ::close(cfd);
        }
    }

    void handle(int fd, const State& s, const Config& cfg) {
        char buf[2048];
        std::string req;
        for (;;) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<std::size_t>(n));
            if (req.size() > 4096) break;
            if (req.find("\r\n\r\n") != std::string::npos) break;
        }
        if (req.empty()) return;
        const std::size_t eol = req.find("\r\n");
        const std::string line = req.substr(0, eol == std::string::npos ? req.size() : eol);
        // Parse: METHOD SP TARGET SP VERSION
        const std::size_t sp1 = line.find(' ');
        const std::size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : line.find(' ', sp1 + 1);
        if (sp1 == std::string::npos || sp2 == std::string::npos) {
            sendAll(fd, httpResponse(404, "text/plain", "bad request\n"));
            return;
        }
        const std::string method = line.substr(0, sp1);
        const std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);
        const std::size_t q = target.find('?');
        const std::string path = target.substr(0, q);
        const std::string query = (q == std::string::npos) ? "" : target.substr(q + 1);

        if (method == "GET" && path == "/") {
            sendAll(fd, httpResponse(200, "text/html; charset=utf-8", webuiHtml()));
            return;
        }
        if (method == "GET" && path == "/api/state") {
            // Optional ?since=N: return only samples with tick > N.
            std::uint64_t since = 0;
            bool haveSince = false;
            std::size_t p = query.find("since=");
            if (p != std::string::npos) {
                since = std::strtoull(query.c_str() + p + 6, nullptr, 10);
                haveSince = true;
            }
            std::string body = "[";
            bool first = true;
            for (const std::string& j : ring) {
                if (haveSince) {
                    // Cheap tick extraction: samples start with {"tick":N,
                    const std::size_t t = j.find("\"tick\":");
                    if (t != std::string::npos) {
                        const std::uint64_t tick = std::strtoull(j.c_str() + t + 7, nullptr, 10);
                        if (tick <= since) continue;
                    }
                }
                if (!first) body += ",";
                first = false;
                body += j;
            }
            body += "]";
            sendAll(fd, httpResponse(200, "application/json", body));
            return;
        }
        if (method == "GET" && path == "/api/meta") {
            std::string body = "{";
            body += "\"seed\":" + std::to_string(s.seed);
            body += ",\"entryCount\":" + std::to_string(cfg.entryCount);
            body += ",\"innerCount\":" + std::to_string(cfg.innerCount);
            body += ",\"dim\":" + std::to_string(cfg.dim);
            body += ",\"outCount\":" + std::to_string(cfg.outCount);
            body += ",\"outTopK\":" + std::to_string(cfg.outTopK);
            body += ",\"emotionZone\":" + std::to_string(cfg.emotionZone);
            body += ",\"emotionDirs\":" + std::to_string(cfg.emotionDirs);
            body += ",\"ringCap\":" + std::to_string(ringCap);
            body += ",\"every\":" + std::to_string(every);
            body += ",\"paused\":" + std::string(paused ? "true" : "false");
            body += ",\"tick\":" + std::to_string(s.globalTick);
            body += ",\"tokenCount\":" + std::to_string(s.tokenCount);
            body += ",\"version\":\"VMIND004\"}";
            sendAll(fd, httpResponse(200, "application/json", body));
            return;
        }
        if (method == "GET" && path == "/api/unit") {
            std::size_t p = query.find("id=");
            if (p == std::string::npos) { sendAll(fd, httpResponse(404, "text/plain", "missing id\n")); return; }
            const int id = static_cast<int>(std::strtol(query.c_str() + p + 3, nullptr, 10));
            if (id < 0 || id >= cfg.innerCount) { sendAll(fd, httpResponse(404, "text/plain", "id out of range\n")); return; }
            const Unit& u = s.inner[static_cast<std::size_t>(id)];
            std::string body = "{";
            body += "\"id\":" + std::to_string(id);
            body += ",\"act\":" + std::to_string(u.act);
            body += ",\"decay\":" + std::to_string(u.decay);
            body += ",\"restore\":" + std::to_string(u.restore);
            body += ",\"v\":[";
            for (int d = 0; d < cfg.dim; ++d) { if (d) body += ","; body += std::to_string(u.v[static_cast<std::size_t>(d)]); }
            body += "],\"base\":[";
            for (int d = 0; d < cfg.dim; ++d) { if (d) body += ","; body += std::to_string(u.base[static_cast<std::size_t>(d)]); }
            body += "]}";
            sendAll(fd, httpResponse(200, "application/json", body));
            return;
        }
        if (method == "POST" && (path == "/api/pause" || path == "/api/resume")) {
            paused = (path == "/api/pause");
            sendAll(fd, httpResponse(200, "application/json", paused ? "{\"ok\":true,\"paused\":true}" : "{\"ok\":true,\"paused\":false}"));
            return;
        }
        sendAll(fd, httpResponse(404, "text/plain", "not found\n"));
    }

    static std::string webuiHtml() { return std::string(kWebuiPageHtml); }
};

}  // namespace

// ---------------------------------------------------------------------------
// State snapshot: fixed-layout binary, little-endian, CRC32 protected.
// Layout: header | payload.
//   header: magic[8] "VMIND003", version u32 (3), endian marker u32 (0x01020304),
//           entryCount, innerCount, dim, groupCount, groupSize,
//           innerOutDegree, entryOutDegree, topK,
//           outCount, outTopK, outFanout, reflectDegree, outGroupCount,
//           outGroupSize, emotionZone, emotionDirs, emotionSparsity (u32 each),
//           seed, globalTick, tokenCount,
//           entryEdgeCount, innerEdgeCount, reflectEdgeCount,
//           outConvEdgeCount, entrySectionBytes, innerSectionBytes,
//           outSectionBytes, emotionBytes, payloadBytes (u64 each), crc32 (u32).
//   payload: entry units | inner units | out units |
//            entry edges | inner edges | reflex edges | convergence edges |
//            e_ma (f64) | emotion direction matrix (emotionDirs*emotionZone f32).
//     unit: v[dim] f32, base[dim] f32, act f32, decay f32, restore f32
//     edge: to u32, w f32, sim f32
//   CRC32 covers the whole file with the crc32 field treated as zero.
//   The group structure is rebuilt from the runtime configuration; header
//   counts must match exactly or loading fails before any state is used.
// ---------------------------------------------------------------------------
constexpr char kStateMagic[8] = {'V', 'M', 'I', 'N', 'D', '0', '0', '4'};
constexpr char kOldStateMagic3[8] = {'V', 'M', 'I', 'N', 'D', '0', '0', '3'};
constexpr char kOldStateMagic1[8] = {'V', 'M', 'I', 'N', 'D', '0', '0', '1'};
constexpr char kOldStateMagic2[8] = {'V', 'M', 'I', 'N', 'D', '0', '0', '2'};
constexpr std::uint32_t kStateVersion = 4;
constexpr std::uint32_t kStateEndian = 0x01020304u;
constexpr std::size_t kStateHeaderSize = 8 + 19 * 4 + 12 * 8 + 4;  // 200

const std::uint32_t* crcTable() {
    static std::uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        ready = true;
    }
    return table;
}

std::uint32_t crc32Update(std::uint32_t crc, const std::uint8_t* data, std::size_t len) {
    const std::uint32_t* table = crcTable();
    for (std::size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

std::uint32_t crc32Finish(std::uint32_t crc) { return crc ^ 0xFFFFFFFFu; }

void bufU32(std::vector<std::uint8_t>& b, std::uint32_t v) {
    b.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    b.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

void bufU64(std::vector<std::uint8_t>& b, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void bufF32(std::vector<std::uint8_t>& b, float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    bufU32(b, u);
}

struct ByteReader {
    const std::uint8_t* p = nullptr;
    std::size_t n = 0;
    std::size_t off = 0;
    bool ok = true;

    std::uint32_t u32() {
        if (!ok || off + 4 > n) {
            ok = false;
            return 0;
        }
        const std::uint32_t v = static_cast<std::uint32_t>(p[off]) |
                                (static_cast<std::uint32_t>(p[off + 1]) << 8) |
                                (static_cast<std::uint32_t>(p[off + 2]) << 16) |
                                (static_cast<std::uint32_t>(p[off + 3]) << 24);
        off += 4;
        return v;
    }

    std::uint64_t u64() {
        if (!ok || off + 8 > n) {
            ok = false;
            return 0;
        }
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<std::uint64_t>(p[off + static_cast<std::size_t>(i)]) << (8 * i);
        }
        off += 8;
        return v;
    }

    float f32() {
        const std::uint32_t u = u32();
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
};

std::string parentDir(const std::string& path) {
    const std::size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

bool serializeState(const State& s, std::vector<std::uint8_t>& out, std::string& err) {
    const Config& cfg = s.cfg;
    for (const Unit& u : s.entry) {
        if (u.out.size() != static_cast<std::size_t>(cfg.entryOutDegree)) {
            err = "entry unit edge degree does not match snapshot layout";
            return false;
        }
    }
    for (const Unit& u : s.inner) {
        if (u.out.size() != static_cast<std::size_t>(cfg.innerOutDegree)) {
            err = "inner unit edge degree does not match snapshot layout";
            return false;
        }
    }
    if (s.out.size() != static_cast<std::size_t>(cfg.outCount) ||
        s.reflect.size() != static_cast<std::size_t>(cfg.entryCount) * static_cast<std::size_t>(cfg.reflectDegree) ||
        s.outConv.size() != static_cast<std::size_t>(cfg.outCount) * static_cast<std::size_t>(cfg.outFanout) ||
        s.emotionDirs.size() != static_cast<std::size_t>(cfg.emotionDirs) * static_cast<std::size_t>(cfg.emotionZone)) {
        err = "out-layer buffers do not match snapshot layout";
        return false;
    }
    const std::uint64_t entryEdgeCount =
        static_cast<std::uint64_t>(cfg.entryCount) * static_cast<std::uint64_t>(cfg.entryOutDegree);
    const std::uint64_t innerEdgeCount =
        static_cast<std::uint64_t>(cfg.innerCount) * static_cast<std::uint64_t>(cfg.innerOutDegree);
    const std::uint64_t reflectEdgeCount =
        static_cast<std::uint64_t>(cfg.entryCount) * static_cast<std::uint64_t>(cfg.reflectDegree);
    const std::uint64_t outConvEdgeCount =
        static_cast<std::uint64_t>(cfg.outCount) * static_cast<std::uint64_t>(cfg.outFanout);
    const std::uint64_t unitBytes = static_cast<std::uint64_t>(2 * cfg.dim + 3) * 4;
    const std::uint64_t entrySectionBytes = static_cast<std::uint64_t>(cfg.entryCount) * unitBytes;
    const std::uint64_t innerSectionBytes = static_cast<std::uint64_t>(cfg.innerCount) * unitBytes;
    const std::uint64_t outSectionBytes = static_cast<std::uint64_t>(cfg.outCount) * unitBytes;
    const std::uint64_t entryEdgeBytes = entryEdgeCount * 12;
    const std::uint64_t innerEdgeBytes = innerEdgeCount * 12;
    const std::uint64_t reflectEdgeBytes = reflectEdgeCount * 12;
    const std::uint64_t outConvEdgeBytes = outConvEdgeCount * 12;
    const std::uint64_t emotionBytes = 16 +
        static_cast<std::uint64_t>(cfg.emotionDirs) * static_cast<std::uint64_t>(cfg.emotionZone) * 4;  // e_ma + need + dirs

    std::vector<std::uint8_t> payload;
    payload.reserve(static_cast<std::size_t>(entrySectionBytes + innerSectionBytes + outSectionBytes +
                                             entryEdgeBytes + innerEdgeBytes + reflectEdgeBytes + outConvEdgeBytes +
                                             emotionBytes));
    auto putUnit = [&](const Unit& u) {
        for (int d = 0; d < cfg.dim; ++d) bufF32(payload, u.v[d]);
        for (int d = 0; d < cfg.dim; ++d) bufF32(payload, u.base[d]);
        bufF32(payload, u.act);
        bufF32(payload, u.decay);
        bufF32(payload, u.restore);
    };
    auto putEdge = [&](const Edge& e) {
        bufU32(payload, e.to);
        bufF32(payload, e.w);
        bufF32(payload, e.sim);
    };
    for (const Unit& u : s.entry) putUnit(u);
    for (const Unit& u : s.inner) putUnit(u);
    for (const Unit& u : s.out) putUnit(u);
    for (const Unit& u : s.entry) for (const Edge& e : u.out) putEdge(e);
    for (const Unit& u : s.inner) for (const Edge& e : u.out) putEdge(e);
    for (const Edge& e : s.reflect) putEdge(e);
    for (const Edge& e : s.outConv) putEdge(e);
    std::uint64_t emaBits = 0;
    std::memcpy(&emaBits, &s.eMa, sizeof(emaBits));
    bufU64(payload, emaBits);
    std::uint64_t needBits = 0;
    std::memcpy(&needBits, &s.need, sizeof(needBits));
    bufU64(payload, needBits);
    for (float f : s.emotionDirs) bufF32(payload, f);
    const std::uint64_t payloadBytes = static_cast<std::uint64_t>(payload.size());

    std::vector<std::uint8_t> header;
    header.reserve(kStateHeaderSize);
    header.insert(header.end(), kStateMagic, kStateMagic + 8);
    bufU32(header, kStateVersion);
    bufU32(header, kStateEndian);
    bufU32(header, static_cast<std::uint32_t>(cfg.entryCount));
    bufU32(header, static_cast<std::uint32_t>(cfg.innerCount));
    bufU32(header, static_cast<std::uint32_t>(cfg.dim));
    bufU32(header, static_cast<std::uint32_t>(cfg.groupCount));
    bufU32(header, static_cast<std::uint32_t>(cfg.groupSize()));
    bufU32(header, static_cast<std::uint32_t>(cfg.innerOutDegree));
    bufU32(header, static_cast<std::uint32_t>(cfg.entryOutDegree));
    bufU32(header, static_cast<std::uint32_t>(cfg.topK));
    bufU32(header, static_cast<std::uint32_t>(cfg.outCount));
    bufU32(header, static_cast<std::uint32_t>(cfg.outTopK));
    bufU32(header, static_cast<std::uint32_t>(cfg.outFanout));
    bufU32(header, static_cast<std::uint32_t>(cfg.reflectDegree));
    bufU32(header, static_cast<std::uint32_t>(cfg.outGroupCount()));
    bufU32(header, static_cast<std::uint32_t>(cfg.outGroupSize()));
    bufU32(header, static_cast<std::uint32_t>(cfg.emotionZone));
    bufU32(header, static_cast<std::uint32_t>(cfg.emotionDirs));
    bufU32(header, static_cast<std::uint32_t>(cfg.emotionSparsity));
    bufU64(header, s.seed);
    bufU64(header, s.globalTick);
    bufU64(header, s.tokenCount);
    bufU64(header, entryEdgeCount);
    bufU64(header, innerEdgeCount);
    bufU64(header, reflectEdgeCount);
    bufU64(header, outConvEdgeCount);
    bufU64(header, entrySectionBytes);
    bufU64(header, innerSectionBytes);
    bufU64(header, outSectionBytes);
    bufU64(header, emotionBytes);
    bufU64(header, payloadBytes);
    bufU32(header, 0);  // crc32 placeholder
    std::uint32_t crc = 0xFFFFFFFFu;
    crc = crc32Update(crc, header.data(), header.size());
    crc = crc32Update(crc, payload.data(), payload.size());
    crc = crc32Finish(crc);
    const std::size_t crcPos = header.size() - 4;
    header[crcPos] = static_cast<std::uint8_t>(crc & 0xFFu);
    header[crcPos + 1] = static_cast<std::uint8_t>((crc >> 8) & 0xFFu);
    header[crcPos + 2] = static_cast<std::uint8_t>((crc >> 16) & 0xFFu);
    header[crcPos + 3] = static_cast<std::uint8_t>((crc >> 24) & 0xFFu);
    out = std::move(header);
    out.insert(out.end(), payload.begin(), payload.end());
    return true;
}

bool saveStateSnapshot(const std::string& path, const State& s, std::string& err) {
    std::vector<std::uint8_t> blob;
    if (!serializeState(s, blob, err)) return false;
    const std::string tmp = path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot create temp state file '" + tmp + "': " + std::strerror(errno);
        return false;
    }
    bool ok = true;
    if (::fchmod(fd, 0600) != 0) {
        err = "cannot set permissions on temp state file '" + tmp + "': " + std::strerror(errno);
        ok = false;
    }
    std::size_t done = 0;
    while (ok && done < blob.size()) {
        const ssize_t n = ::write(fd, blob.data() + done, blob.size() - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "cannot write temp state file '" + tmp + "': " + std::strerror(errno);
            ok = false;
            break;
        }
        done += static_cast<std::size_t>(n);
    }
    if (ok && ::fsync(fd) != 0) {
        err = "cannot fsync temp state file '" + tmp + "': " + std::strerror(errno);
        ok = false;
    }
    if (::close(fd) != 0 && ok) {
        err = "cannot close temp state file '" + tmp + "': " + std::strerror(errno);
        ok = false;
    }
    if (ok && ::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "cannot rename temp state file to '" + path + "': " + std::strerror(errno);
        ok = false;
    }
    if (!ok) {
        ::unlink(tmp.c_str());
        return false;
    }
    // Best effort: make the directory entry durable as well.
    const std::string dir = parentDir(path);
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
    return true;
}

enum class LoadStatus { Loaded, NotFound, Error };

LoadStatus loadStateSnapshot(const std::string& path, const Config& cfg,
                             std::optional<State>& out, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT) return LoadStatus::NotFound;
        err = "cannot open state file '" + path + "': " + std::strerror(errno);
        return LoadStatus::Error;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err = "cannot stat state file '" + path + "': " + std::strerror(errno);
        ::close(fd);
        return LoadStatus::Error;
    }
    if (st.st_size < static_cast<off_t>(kStateHeaderSize)) {
        err = "state file '" + path + "' is truncated: smaller than header";
        ::close(fd);
        return LoadStatus::Error;
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(st.st_size));
    std::size_t got = 0;
    while (got < buf.size()) {
        const ssize_t n = ::read(fd, buf.data() + got, buf.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "cannot read state file '" + path + "': " + std::strerror(errno);
            ::close(fd);
            return LoadStatus::Error;
        }
        if (n == 0) break;
        got += static_cast<std::size_t>(n);
    }
    ::close(fd);

    auto fail = [&](const std::string& message) {
        err = "state file '" + path + "': " + message;
        return LoadStatus::Error;
    };
    if (got < kStateHeaderSize) return fail("truncated: shorter than header");
    if (got != buf.size()) return fail("truncated: file shrank while reading");
    // Old v1/v2 snapshots: explicit refusal (layout changed in v3).
    if (std::memcmp(buf.data(), kOldStateMagic1, 8) == 0) {
        return fail("old snapshot version 1 not supported");
    }
    if (std::memcmp(buf.data(), kOldStateMagic2, 8) == 0) {
        return fail("old snapshot version 2 not supported");
    }
    if (std::memcmp(buf.data(), kOldStateMagic3, 8) == 0) {
        return fail("old snapshot version 3 not supported");
    }
    if (std::memcmp(buf.data(), kStateMagic, 8) != 0) {
        return fail("bad magic (not a vector_mind snapshot)");
    }

    ByteReader r{buf.data() + 8, buf.size() - 8};
    const std::uint32_t version = r.u32();
    const std::uint32_t endian = r.u32();
    const std::uint32_t entryCount = r.u32();
    const std::uint32_t innerCount = r.u32();
    const std::uint32_t dim = r.u32();
    const std::uint32_t groupCount = r.u32();
    const std::uint32_t groupSize = r.u32();
    const std::uint32_t innerOutDegree = r.u32();
    const std::uint32_t entryOutDegree = r.u32();
    const std::uint32_t topK = r.u32();
    const std::uint32_t outCount = r.u32();
    const std::uint32_t outTopK = r.u32();
    const std::uint32_t outFanout = r.u32();
    const std::uint32_t reflectDegree = r.u32();
    const std::uint32_t outGroupCount = r.u32();
    const std::uint32_t outGroupSize = r.u32();
    const std::uint32_t emotionZone = r.u32();
    const std::uint32_t emotionDirs = r.u32();
    const std::uint32_t emotionSparsity = r.u32();
    const std::uint64_t seed = r.u64();
    const std::uint64_t globalTick = r.u64();
    const std::uint64_t tokenCount = r.u64();
    const std::uint64_t entryEdgeCount = r.u64();
    const std::uint64_t innerEdgeCount = r.u64();
    const std::uint64_t reflectEdgeCount = r.u64();
    const std::uint64_t outConvEdgeCount = r.u64();
    const std::uint64_t entrySectionBytes = r.u64();
    const std::uint64_t innerSectionBytes = r.u64();
    const std::uint64_t outSectionBytes = r.u64();
    const std::uint64_t emotionBytes = r.u64();
    const std::uint64_t payloadBytes = r.u64();
    const std::uint32_t storedCrc = r.u32();
    if (!r.ok || r.off != kStateHeaderSize - 8) return fail("malformed header");
    if (version != kStateVersion) {
        return fail("unsupported version " + std::to_string(version));
    }
    if (endian != kStateEndian) return fail("endian marker mismatch");
    if (entryCount != static_cast<std::uint32_t>(cfg.entryCount) ||
        innerCount != static_cast<std::uint32_t>(cfg.innerCount) ||
        dim != static_cast<std::uint32_t>(cfg.dim) ||
        groupCount != static_cast<std::uint32_t>(cfg.groupCount) ||
        groupSize != static_cast<std::uint32_t>(cfg.groupSize()) ||
        innerOutDegree != static_cast<std::uint32_t>(cfg.innerOutDegree) ||
        entryOutDegree != static_cast<std::uint32_t>(cfg.entryOutDegree) ||
        topK != static_cast<std::uint32_t>(cfg.topK) ||
        outCount != static_cast<std::uint32_t>(cfg.outCount) ||
        outTopK != static_cast<std::uint32_t>(cfg.outTopK) ||
        outFanout != static_cast<std::uint32_t>(cfg.outFanout) ||
        reflectDegree != static_cast<std::uint32_t>(cfg.reflectDegree) ||
        outGroupCount != static_cast<std::uint32_t>(cfg.outGroupCount()) ||
        outGroupSize != static_cast<std::uint32_t>(cfg.outGroupSize()) ||
        emotionZone != static_cast<std::uint32_t>(cfg.emotionZone) ||
        emotionDirs != static_cast<std::uint32_t>(cfg.emotionDirs) ||
        emotionSparsity != static_cast<std::uint32_t>(cfg.emotionSparsity)) {
        return fail("topology mismatch (snapshot layout differs from this run's parameters)");
    }
    const std::uint64_t unitBytes = static_cast<std::uint64_t>(2 * cfg.dim + 3) * 4;
    const std::uint64_t wantEntryEdges =
        static_cast<std::uint64_t>(cfg.entryCount) * static_cast<std::uint64_t>(cfg.entryOutDegree);
    const std::uint64_t wantInnerEdges =
        static_cast<std::uint64_t>(cfg.innerCount) * static_cast<std::uint64_t>(cfg.innerOutDegree);
    const std::uint64_t wantReflectEdges =
        static_cast<std::uint64_t>(cfg.entryCount) * static_cast<std::uint64_t>(cfg.reflectDegree);
    const std::uint64_t wantOutConvEdges =
        static_cast<std::uint64_t>(cfg.outCount) * static_cast<std::uint64_t>(cfg.outFanout);
    const std::uint64_t wantEmotionBytes = 16 +
        static_cast<std::uint64_t>(cfg.emotionDirs) * static_cast<std::uint64_t>(cfg.emotionZone) * 4;  // e_ma + need + dirs
    if (entryEdgeCount != wantEntryEdges || innerEdgeCount != wantInnerEdges ||
        reflectEdgeCount != wantReflectEdges || outConvEdgeCount != wantOutConvEdges) {
        return fail("edge count mismatch");
    }
    if (entrySectionBytes != static_cast<std::uint64_t>(cfg.entryCount) * unitBytes ||
        innerSectionBytes != static_cast<std::uint64_t>(cfg.innerCount) * unitBytes ||
        outSectionBytes != static_cast<std::uint64_t>(cfg.outCount) * unitBytes ||
        entrySectionBytes + innerSectionBytes + outSectionBytes +
            (entryEdgeCount + innerEdgeCount + reflectEdgeCount + outConvEdgeCount) * 12 +
            emotionBytes != payloadBytes) {
        return fail("section byte length mismatch");
    }
    if (emotionBytes != wantEmotionBytes) return fail("emotion section length mismatch");
    const std::size_t bodyBytes = buf.size() - kStateHeaderSize;
    if (payloadBytes != static_cast<std::uint64_t>(bodyBytes)) {
        if (payloadBytes > static_cast<std::uint64_t>(bodyBytes)) {
            return fail("truncated: payload shorter than declared");
        }
        return fail("size mismatch: unexpected trailing bytes");
    }
    std::uint32_t crc = 0xFFFFFFFFu;
    crc = crc32Update(crc, buf.data(), kStateHeaderSize - 4);
    const std::uint8_t zero4[4] = {0, 0, 0, 0};
    crc = crc32Update(crc, zero4, 4);
    if (payloadBytes > 0) {
        crc = crc32Update(crc, buf.data() + kStateHeaderSize, static_cast<std::size_t>(payloadBytes));
    }
    crc = crc32Finish(crc);
    if (crc != storedCrc) return fail("CRC32 mismatch (snapshot corrupted)");

    ByteReader pr{buf.data() + kStateHeaderSize, static_cast<std::size_t>(payloadBytes)};
    std::vector<Unit> entry(static_cast<std::size_t>(cfg.entryCount), Unit(cfg.dim));
    std::vector<Unit> inner(static_cast<std::size_t>(cfg.innerCount), Unit(cfg.dim));
    std::vector<Unit> outUnits(static_cast<std::size_t>(cfg.outCount), Unit(cfg.dim));
    auto readUnit = [&](Unit& u) -> bool {
        for (int d = 0; d < cfg.dim; ++d) u.v[d] = pr.f32();
        for (int d = 0; d < cfg.dim; ++d) u.base[d] = pr.f32();
        u.act = pr.f32();
        u.decay = pr.f32();
        u.restore = pr.f32();
        if (!pr.ok) return false;
        if (!std::isfinite(u.act) || u.act < 0.0f) return false;
        if (!std::isfinite(u.decay) || u.decay <= 0.0f || u.decay > 1.0f) return false;
        if (!std::isfinite(u.restore) || u.restore <= 0.0f || u.restore > 1.0f) return false;
        for (int d = 0; d < cfg.dim; ++d) {
            if (!std::isfinite(u.v[d]) || !std::isfinite(u.base[d])) return false;
        }
        return true;
    };
    for (Unit& u : entry) {
        if (!readUnit(u)) return fail("invalid entry unit data");
    }
    for (Unit& u : inner) {
        if (!readUnit(u)) return fail("invalid inner unit data");
    }
    for (Unit& u : outUnits) {
        if (!readUnit(u)) return fail("invalid out unit data");
    }
    auto readEdges = [&](std::vector<Unit>& units, int outDegree, const char* what) -> bool {
        for (Unit& u : units) {
            u.out.resize(static_cast<std::size_t>(outDegree));
            for (int k = 0; k < outDegree; ++k) {
                const std::uint32_t to = pr.u32();
                const float w = pr.f32();
                const float sim = pr.f32();
                if (!pr.ok) {
                    err = "state file '" + path + "': truncated edge data (" + what + ")";
                    return false;
                }
                if (to >= static_cast<std::uint32_t>(cfg.innerCount)) {
                    err = "state file '" + path + "': edge target out of range (" + what + ")";
                    return false;
                }
                if (!std::isfinite(w) || w < 0.0f || w > 1.0f) {
                    err = "state file '" + path + "': edge weight out of range (" + what + ")";
                    return false;
                }
                if (!std::isfinite(sim) || sim < 0.0f || sim > 1.0f) {
                    err = "state file '" + path + "': edge similarity out of range (" + what + ")";
                    return false;
                }
                u.out[static_cast<std::size_t>(k)] = Edge{to, w, sim};
            }
        }
        return true;
    };
    auto readEdgeVec = [&](std::vector<Edge>& edges, std::uint32_t targetLimit, const char* what) -> bool {
        for (Edge& e : edges) {
            const std::uint32_t to = pr.u32();
            const float w = pr.f32();
            const float sim = pr.f32();
            if (!pr.ok) {
                err = "state file '" + path + "': truncated edge data (" + what + ")";
                return false;
            }
            if (to >= targetLimit) {
                err = "state file '" + path + "': edge target out of range (" + what + ")";
                return false;
            }
            if (!std::isfinite(w) || w < 0.0f || w > 1.0f) {
                err = "state file '" + path + "': edge weight out of range (" + what + ")";
                return false;
            }
            if (!std::isfinite(sim) || sim < 0.0f || sim > 1.0f) {
                err = "state file '" + path + "': edge similarity out of range (" + what + ")";
                return false;
            }
            e = Edge{to, w, sim};
        }
        return true;
    };
    if (!readEdges(entry, cfg.entryOutDegree, "entry")) return LoadStatus::Error;
    if (!readEdges(inner, cfg.innerOutDegree, "inner")) return LoadStatus::Error;
    std::vector<Edge> reflect(static_cast<std::size_t>(cfg.entryCount) * static_cast<std::size_t>(cfg.reflectDegree));
    std::vector<Edge> outConv(static_cast<std::size_t>(cfg.outCount) * static_cast<std::size_t>(cfg.outFanout));
    if (!readEdgeVec(reflect, static_cast<std::uint32_t>(cfg.outCount), "reflex")) return LoadStatus::Error;
    if (!readEdgeVec(outConv, static_cast<std::uint32_t>(cfg.innerCount), "convergence")) return LoadStatus::Error;
    const std::uint64_t emaBits = pr.u64();
    double fema = 0.0;
    std::memcpy(&fema, &emaBits, sizeof(fema));
    if (!pr.ok || !std::isfinite(fema) || fema < 0.0) return fail("invalid e_ma");
    const std::uint64_t needBits = pr.u64();
    double fneed = 0.0;
    std::memcpy(&fneed, &needBits, sizeof(fneed));
    if (!pr.ok || !std::isfinite(fneed) || fneed < 0.0 || fneed > 1.0) return fail("invalid need");
    std::vector<float> loadedEmotionDirs(static_cast<std::size_t>(cfg.emotionDirs) * static_cast<std::size_t>(cfg.emotionZone));
    for (float& f : loadedEmotionDirs) {
        f = pr.f32();
        if (!pr.ok || !std::isfinite(f)) return fail("invalid emotion direction data");
    }
    if (!pr.ok || pr.off != pr.n) return fail("payload has unread or missing bytes");

    State loaded(cfg, seed);
    loaded.entry = std::move(entry);
    loaded.inner = std::move(inner);
    loaded.out = std::move(outUnits);
    loaded.reflect = std::move(reflect);
    loaded.outConv = std::move(outConv);
    loaded.emotionDirs = std::move(loadedEmotionDirs);
    loaded.eMa = fema;
    loaded.need = fneed;
    loaded.globalTick = globalTick;
    loaded.tokenCount = tokenCount;
    loaded.buildIncoming();
    out = std::move(loaded);
    return LoadStatus::Loaded;
}

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

// Inject using a semantic word vector: pick entry units whose base vector is
// most aligned with the word vector and activate them with signed amplitudes.
void injectWordVector(State& s, const std::vector<float>& wv, const float* amounts) {
    (void)amounts;
    const int E = s.cfg.entryCount;
    const int dim = s.cfg.dim;
    std::vector<std::pair<float, int>> rank;
    rank.reserve(static_cast<std::size_t>(E));
    for (int i = 0; i < E; ++i) {
        double dot = 0.0, n2 = 0.0;
        const Unit& u = s.entry[static_cast<std::size_t>(i)];
        for (int d = 0; d < dim; ++d) {
            dot += static_cast<double>(wv[static_cast<std::size_t>(d)]) * static_cast<double>(u.base[static_cast<std::size_t>(d)]);
            n2 += static_cast<double>(u.base[static_cast<std::size_t>(d)]) * static_cast<double>(u.base[static_cast<std::size_t>(d)]);
        }
        const float c = static_cast<float>(dot / (std::sqrt(n2) + 1e-12));
        if (c > 0.0f) rank.emplace_back(c, i);
    }
    std::sort(rank.begin(), rank.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const int kTop = std::min(s.cfg.entryTopK, static_cast<int>(rank.size()));
    if (kTop <= 0) return;
    const float needScale = 1.0f + s.cfg.needGain * static_cast<float>(s.need);
    const float topCos = rank[0].first;
    double wsum = 0.0;
    std::vector<float> weights(static_cast<std::size_t>(kTop));
    for (int r = 0; r < kTop; ++r) {
        const float c = rank[static_cast<std::size_t>(r)].first;
        const float w = std::pow(c / (topCos + 1e-12), s.cfg.entryPower);
        weights[static_cast<std::size_t>(r)] = w;
        wsum += static_cast<double>(w);
    }
    for (int r = 0; r < kTop; ++r) {
        Unit& u = s.entry[static_cast<std::size_t>(rank[static_cast<std::size_t>(r)].second)];
        const float amp = s.cfg.entryScale * weights[static_cast<std::size_t>(r)] * needScale;
        u.act = std::min(kEntryMaxAct, u.act + amp);
        for (int d = 0; d < dim; ++d) {
            u.v[static_cast<std::size_t>(d)] = 0.85f * u.v[static_cast<std::size_t>(d)] + 0.15f * wv[static_cast<std::size_t>(d)];
        }
        normalizeVec(u.v, u.base);
    }
    (void)wsum;
}

// Temporary router only: maps a token to a deterministic entry-pattern key.
// Built-in words and unknown words both end up in the same entry boundary.
std::uint64_t routeKey(const std::string& token) {
    static const char* const vocab[] = {"我", "你", "好", "不", "记忆", "性格", "等待", "输入"};
    for (int i = 0; i < 8; ++i) {
        if (token == vocab[i]) {
            return 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(i + 1) + 0xA0761D6478BD642FULL;
        }
    }
    return fnv1a(token) ^ 0xE7037ED1A0B428DBULL;
}

// A token perturbs a few entry units with a fixed pattern (same token ->
// same pattern). Entry activations linger; new tokens add onto them.
void injectToken(State& s, const std::string& token) {
    if (s.wordVectors != nullptr) {
        const std::vector<float>* wv = s.wordVectors->find(token);
        if (wv != nullptr) {
            static const float semAmounts[3] = {0.95f, 0.60f, 0.30f};
            injectWordVector(s, *wv, semAmounts);
            return;
        }
        // OOV falls back to the original hash route.
    }
    const Rng patternBase = Rng(routeKey(token));
    Rng rng(patternBase.state);
    const float amounts[3] = {0.95f, 0.60f, 0.30f};
    // Need/deprivation raises entry sensitivity when quiet for a while.
    const float needScale = 1.0f + s.cfg.needGain * static_cast<float>(s.need);
    std::array<int, 3> idx{};
    for (int r = 0; r < 3; ++r) {
        int c = rng.below(s.cfg.entryCount);
        bool dup = true;
        while (dup) {
            dup = false;
            for (int k = 0; k < r; ++k) {
                if (idx[static_cast<std::size_t>(k)] == c) { dup = true; break; }
            }
            if (dup) c = (c + 1) % s.cfg.entryCount;
        }
        idx[static_cast<std::size_t>(r)] = c;
    }
    for (int r = 0; r < 3; ++r) {
        Unit& u = s.entry[static_cast<std::size_t>(idx[static_cast<std::size_t>(r)])];
        u.act = std::min(kEntryMaxAct, u.act + amounts[r] * needScale);
        for (int d = 0; d < s.cfg.dim; ++d) {
            u.v[d] += rng.uniform(-0.10f, 0.10f);
        }
        normalizeVec(u.v, u.base);
    }
}

void tick(State& s) {
    const Config& cfg = s.cfg;
    const int N = cfg.innerCount;
    const int dim = cfg.dim;
    const int groupSize = cfg.groupSize();
    const int entryCount = cfg.entryCount;
    ++s.globalTick;
    s.lastFullRefreshCount = 0;
    s.lastDirtyRefreshCount = 0;
    s.lastDirtyUnits = 0;
    std::vector<float>& actPrev = s.scratchActPrev;
    std::vector<float>& inp = s.scratchInp;
    std::vector<float>& cand = s.scratchCand;
    std::vector<float>& next = s.scratchNext;
    std::vector<float>& groupMax = s.scratchGroupMax;
    const bool incremental = cfg.simIncremental;
    for (int i = 0; i < N; ++i) {
        actPrev[i] = s.inner[i].act;
        inp[i] = 0.0f;
        next[i] = 0.0f;
    }
    for (int i = 0; i < entryCount; ++i) s.scratchEntryActPrev[i] = s.entry[i].act;
    // Fatigue signal x_t = entryActSum / entryCount (external input energy).
    // Empty input -> entry decays -> x_t -> 0 -> eMa falls (recovery).
    if (cfg.emotionZone > 0) {
        double entrySumAct = 0.0;
        for (int i = 0; i < entryCount; ++i) entrySumAct += static_cast<double>(s.entry[i].act);
        const double xT = entrySumAct / static_cast<double>(entryCount);
        const double beta = static_cast<double>(cfg.fatigueEma);
        s.eMa = (1.0 - beta) * s.eMa + beta * xT;
    }
    // Need signal: quiet (x_t ~ 0) -> d rises toward 1; input -> d falls
    // proportional to input strength (satisfaction).
    if (cfg.needGain > 0.0f) {
        double entrySumAct = 0.0;
        for (int i = 0; i < entryCount; ++i) entrySumAct += static_cast<double>(s.entry[i].act);
        const double xT = entrySumAct / static_cast<double>(entryCount);
        if (xT <= 1e-6) {
            s.need += static_cast<double>(cfg.needRise) * (1.0 - s.need);
        } else {
            const double strength = std::min(1.0, xT / static_cast<double>(cfg.needXRef));
            s.need *= (1.0 - static_cast<double>(cfg.needDecay) * strength);
        }
        if (s.need < 0.0) s.need = 0.0;
        if (s.need > 1.0) s.need = 1.0;
    }
    std::fill(groupMax.begin(), groupMax.end(), 0.0f);
    for (int o = 0; o < cfg.outCount; ++o) {
        s.scratchOutActPrev[static_cast<std::size_t>(o)] = s.out[static_cast<std::size_t>(o)].act;
        s.scratchOutInp[static_cast<std::size_t>(o)] = 0.0f;
        s.scratchOutNext[static_cast<std::size_t>(o)] = 0.0f;
    }

    // 1) Neighbor influence summary, cosine-modulated:
    //    e.w * (0.5 + 0.5*cos(v_i, v_j)). Non-negative, since sim in [0, 1].
    for (int i = 0; i < N; ++i) {
        const float a = s.inner[i].act;
        if (a <= 1e-8f) continue;
        for (const Edge& e : s.inner[i].out) inp[e.to] += e.w * e.sim * a;
    }
    for (int i = 0; i < entryCount; ++i) {
        const float a = s.entry[i].act;
        if (a <= 1e-8f) continue;
        for (const Edge& e : s.entry[i].out) inp[e.to] += e.w * e.sim * a;
    }
    // 1b) Output boundary layer input: reflex arc (entry -> out) + cortical
    //     convergence (inner -> out, gathered per out in fixed order).
    //     This only reads current activations; inner main chain is untouched.
    {
        const int outCount = cfg.outCount;
        const int fanout = cfg.outFanout;
        const float rscale = cfg.reflectScale;
        for (int o = 0; o < outCount; ++o) {
            float sum = 0.0f;
            if (rscale != 0.0f) {
                for (const State::InEdge& ie : s.reflectIncoming[static_cast<std::size_t>(o)]) {
                    const Edge& e = s.reflect[static_cast<std::size_t>(ie.src) * cfg.reflectDegree + ie.edgeIdx];
                    sum += (e.w * rscale * e.sim) * s.entry[ie.src].act;
                }
            }
            const std::size_t base = static_cast<std::size_t>(o) * fanout;
            for (int k = 0; k < fanout; ++k) {
                const Edge& e = s.outConv[base + static_cast<std::size_t>(k)];
                sum += (e.w * e.sim) * s.inner[e.to].act;
            }
            s.scratchOutInp[static_cast<std::size_t>(o)] = sum;
        }
    }

    // 2) Activation update candidates.
    for (int i = 0; i < N; ++i) {
        const Unit& u = s.inner[i];
        cand[i] = u.decay * u.act + kGain * inp[i];
    }
    for (int i = 0; i < N; ++i) {
        float& m = groupMax[i / groupSize];
        if (cand[i] > m) m = cand[i];
    }

    // 3) Group-relative lateral inhibition (subtract group max) + threshold,
    //    soft saturation x/(kSoftSat+x) instead of a hard clamp, then a
    //    sparse top-K and a tiny deterministic tie-break jitter.
    std::vector<std::pair<float, int>> winners;
    winners.reserve(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        float a = cand[i] - kThreshold - kLateral * groupMax[i / groupSize];
        if (a < 0.0f) a = 0.0f;
        a = a / (kSoftSat + a);
        if (a > 0.0f) winners.emplace_back(a, i);
    }
    std::sort(winners.begin(), winners.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                  if (a.first != b.first) return a.first > b.first;
                  return a.second < b.second;
              });
    if (winners.size() > static_cast<std::size_t>(cfg.topK)) {
        winners.resize(static_cast<std::size_t>(cfg.topK));
    }
    for (const auto& p : winners) {
        next[p.second] = std::max(0.0f, p.first + tieJitter(p.second, s.globalTick));
    }
    for (int i = 0; i < N; ++i) s.inner[i].act = next[i];

    // 4) Vector state partial restore/decay (plus normalization).
    for (int i = 0; i < N; ++i) {
        Unit& u = s.inner[i];
        const float r = u.restore;
        float vDelta = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const float oldV = u.v[d];
            u.v[d] = r * u.v[d] + (1.0f - r) * u.base[d];
            const float dv = std::fabs(u.v[d] - oldV);
            if (dv > vDelta) vDelta = dv;
        }
        normalizeVec(u.v, u.base);
        const float aDelta = std::fabs(s.inner[i].act - actPrev[i]);
        s.scratchDirtyInner[i] = (aDelta > cfg.simEps || vDelta > cfg.simEps) ? 1 : 0;
    }
    for (int i = 0; i < entryCount; ++i) {
        Unit& u = s.entry[i];
        const float r = u.restore;
        float vDelta = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const float oldV = u.v[d];
            u.v[d] = r * u.v[d] + (1.0f - r) * u.base[d];
            const float dv = std::fabs(u.v[d] - oldV);
            if (dv > vDelta) vDelta = dv;
        }
        normalizeVec(u.v, u.base);
        const float aDelta = std::fabs(u.act - s.scratchEntryActPrev[i]);
        s.scratchDirtyEntry[i] = (aDelta > cfg.simEps || vDelta > cfg.simEps) ? 1 : 0;
    }

    // 4b) Refresh cached edge similarities. Full mode: every
    //     simRefreshInterval global ticks (all edges). Incremental mode: on
    //     those ticks as well, otherwise only edges touching dirty units
    //     (act or v change > simEps). Large per-unit deltas just mark that
    //     unit dirty; they never force a global refresh.
    //     Note: incremental and full measure about the same on CPU (periodic
    //     full refresh plus ~100 dirty units eat the gain); incremental is a
    //     semantic comparator, not a bottleneck fix.
    const bool fullByInterval =
        (s.globalTick % static_cast<std::uint64_t>(cfg.simRefreshInterval)) == 0;
    if (!incremental) {
        if (fullByInterval) {
            s.refreshSims();
            ++s.lastFullRefreshCount;
        }
    } else if (fullByInterval) {
        s.refreshSims();
        ++s.lastFullRefreshCount;
    } else {
        std::uint64_t dirtyUnits = 0;
        for (int i = 0; i < N; ++i) dirtyUnits += s.scratchDirtyInner[i] != 0 ? 1u : 0u;
        for (int i = 0; i < entryCount; ++i) dirtyUnits += s.scratchDirtyEntry[i] != 0 ? 1u : 0u;
        s.lastDirtyUnits = dirtyUnits;
        ++s.lastDirtyRefreshCount;
        s.refreshDirtySims();
    }

    // 5) Plastic connections: deepen on co-activation, fade when unused,
    //    clamped to [0, 1] to prevent saturation.
    for (int i = 0; i < N; ++i) {
        const float ai = s.inner[i].act;
        for (Edge& e : s.inner[i].out) {
            const float aj = s.inner[e.to].act;
            const float common = ai * aj;
            float w = e.w + kLrPlusInner * common * (1.0f - e.w) - kLrMinus * e.w * (1.0f - common);
            if (w < 0.0f) w = 0.0f;
            if (w > 1.0f) w = 1.0f;
            e.w = w;
        }
    }
    for (int i = 0; i < entryCount; ++i) {
        Unit& u = s.entry[i];
        const float ai = u.act;
        for (Edge& e : u.out) {
            const float aj = s.inner[e.to].act;
            const float common = ai * aj;
            float w = e.w + kLrPlusEntry * common * (1.0f - e.w) - kLrMinus * e.w * (1.0f - common);
            if (w < 0.0f) w = 0.0f;
            if (w > 1.0f) w = 1.0f;
            e.w = w;
        }
    }

    // Entry activation lingers and decays slowly (it is a sensory boundary).
    for (int i = 0; i < entryCount; ++i) {
        Unit& u = s.entry[i];
        u.act *= u.decay;
        if (u.act < 1e-7f) u.act = 0.0f;
    }

    // 6) Output boundary layer update (spinal / motor edge), at tick tail.
    //    cand = decay*act + gain*inp; per-group max lateral inhibition +
    //    threshold; soft saturation; winner-take-all top outTopK with
    //    deterministic tie jitter; v restore + normalize (read-only base).
    {
        const int outCount = cfg.outCount;
        const int outGS = cfg.outGroupSize();
        std::vector<float>& oinp = s.scratchOutInp;
        std::vector<float>& ocand = s.scratchOutCand;
        std::vector<float>& onext = s.scratchOutNext;
        std::vector<float>& ogmax = s.scratchOutGroupMax;
        std::fill(ogmax.begin(), ogmax.end(), 0.0f);
        for (int o = 0; o < outCount; ++o) {
            const Unit& u = s.out[static_cast<std::size_t>(o)];
            ocand[static_cast<std::size_t>(o)] = u.decay * u.act + kGain * oinp[static_cast<std::size_t>(o)];
            float& m = ogmax[static_cast<std::size_t>(o / outGS)];
            if (ocand[static_cast<std::size_t>(o)] > m) m = ocand[static_cast<std::size_t>(o)];
        }
       std::vector<std::pair<float, int>> owinners;
       owinners.reserve(static_cast<std::size_t>(outCount));
        // Fatigue: fold in [1, 2] tightens threshold and soft-saturation k.
        const float fold = (cfg.emotionZone > 0) ?
            std::min(2.0f, 1.0f + cfg.fatigueGain * static_cast<float>(s.eMa)) : 1.0f;
        const float outThreshold = kThreshold * fold;
        const float outSoftSat = kSoftSat * fold;
        for (int o = 0; o < outCount; ++o) {
            float a = ocand[static_cast<std::size_t>(o)] - outThreshold -
                      kLateral * ogmax[static_cast<std::size_t>(o / outGS)];
            if (a < 0.0f) a = 0.0f;
            a = a / (outSoftSat + a);
            if (a > 0.0f) owinners.emplace_back(a, o);
        }
        std::sort(owinners.begin(), owinners.end(),
                  [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                  });
        if (owinners.size() > static_cast<std::size_t>(cfg.outTopK)) {
            owinners.resize(static_cast<std::size_t>(cfg.outTopK));
        }
        for (const auto& p : owinners) {
            onext[static_cast<std::size_t>(p.second)] =
                std::max(0.0f, p.first + tieJitter(p.second, s.globalTick));
        }
        for (int o = 0; o < outCount; ++o) {
            s.out[static_cast<std::size_t>(o)].act = onext[static_cast<std::size_t>(o)];
        }
        // Out vector restore + normalize + dirty flag (v read-only otherwise).
        for (int o = 0; o < outCount; ++o) {
            Unit& u = s.out[static_cast<std::size_t>(o)];
            const float r = u.restore;
            float vDelta = 0.0f;
            for (int d = 0; d < dim; ++d) {
                const float oldV = u.v[d];
                u.v[d] = r * u.v[d] + (1.0f - r) * u.base[d];
                const float dv = std::fabs(u.v[d] - oldV);
                if (dv > vDelta) vDelta = dv;
            }
            normalizeVec(u.v, u.base);
            const float aDelta = std::fabs(u.act - s.scratchOutActPrev[static_cast<std::size_t>(o)]);
            s.scratchDirtyOut[static_cast<std::size_t>(o)] =
                (aDelta > cfg.simEps || vDelta > cfg.simEps) ? 1 : 0;
        }
        // Out-side plasticity: reflex edges (entryAct * outAct), convergence
        // edges (outAct * innerAct); clamped to [0, 1].
        for (int i = 0; i < entryCount; ++i) {
            const float ai = s.entry[i].act;
            for (int k = 0; k < cfg.reflectDegree; ++k) {
                Edge& e = s.reflect[static_cast<std::size_t>(i) * cfg.reflectDegree + k];
                const float aj = s.out[e.to].act;
                const float common = ai * aj;
                float w = e.w + kLrPlusEntry * common * (1.0f - e.w) - kLrMinus * e.w * (1.0f - common);
                if (w < 0.0f) w = 0.0f;
                if (w > 1.0f) w = 1.0f;
                e.w = w;
            }
        }
        for (int o = 0; o < outCount; ++o) {
            const float ao = s.out[static_cast<std::size_t>(o)].act;
            const std::size_t base = static_cast<std::size_t>(o) * cfg.outFanout;
            for (int k = 0; k < cfg.outFanout; ++k) {
                Edge& e = s.outConv[base + static_cast<std::size_t>(k)];
                const float aj = s.inner[e.to].act;
                const float common = ao * aj;
                float w = e.w + kLrPlusInner * common * (1.0f - e.w) - kLrMinus * e.w * (1.0f - common);
                if (w < 0.0f) w = 0.0f;
                if (w > 1.0f) w = 1.0f;
                e.w = w;
            }
        }
    }
}

std::string shortenToken(const std::string& token) {
    const std::size_t kMaxBytes = 30;
    if (token.size() <= kMaxBytes) return token;
    return token.substr(0, kMaxBytes) + "...";
}

void printSummary(const State& s, const std::string& token, std::size_t tokenNo, bool debug) {
    const Config& cfg = s.cfg;
    double innerAct = 0.0;
    double energy = 0.0;
    double entryAct = 0.0;
    std::vector<std::pair<float, int>> innerRank;
    innerRank.reserve(static_cast<std::size_t>(cfg.innerCount));
    std::vector<std::pair<float, int>> entryRank;
    entryRank.reserve(static_cast<std::size_t>(cfg.entryCount));
    std::vector<std::pair<float, int>> outRank;
    outRank.reserve(static_cast<std::size_t>(cfg.outCount));

    for (int i = 0; i < cfg.innerCount; ++i) {
        const float a = s.inner[static_cast<std::size_t>(i)].act;
        innerAct += static_cast<double>(a);
        energy += static_cast<double>(a) * static_cast<double>(a);
        if (a > 1e-6f) innerRank.emplace_back(a, i);
    }
    for (int i = 0; i < cfg.entryCount; ++i) {
        const float a = s.entry[static_cast<std::size_t>(i)].act;
        entryAct += static_cast<double>(a);
        if (a > 1e-6f) entryRank.emplace_back(a, i);
    }
    for (int o = 0; o < cfg.outCount; ++o) {
        const float a = s.out[static_cast<std::size_t>(o)].act;
        if (a > 1e-6f) outRank.emplace_back(a, o);
    }
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    std::sort(innerRank.begin(), innerRank.end(), cmp);
    std::sort(entryRank.begin(), entryRank.end(), cmp);
    std::sort(outRank.begin(), outRank.end(), cmp);

    int dupPairs = 0;
    float minGap = 0.0f;
    const std::size_t topN = std::min<std::size_t>(innerRank.size(), 5);
    if (topN >= 2) minGap = innerRank[0].first - innerRank[1].first;
    for (std::size_t k = 0; k + 1 < topN; ++k) {
        const float gap = innerRank[k].first - innerRank[k + 1].first;
        if (gap < minGap) minGap = gap;
        if (gap < kTopGapEps) ++dupPairs;
    }
    int outDupPairs = 0;
    float outMinGap = 0.0f;
    const std::size_t outTopN = std::min<std::size_t>(outRank.size(), static_cast<std::size_t>(cfg.outTopK));
    if (outTopN >= 2) outMinGap = outRank[0].first - outRank[1].first;
    for (std::size_t k = 0; k + 1 < outTopN; ++k) {
        const float gap = outRank[k].first - outRank[k + 1].first;
        if (gap < outMinGap) outMinGap = gap;
        if (gap < kTopGapEps) ++outDupPairs;
    }

    std::cout << "token#" << tokenNo << " \"" << shortenToken(token) << "\""
              << " inner_act=" << std::fixed << std::setprecision(4) << innerAct
              << " energy=" << energy
              << " entry_act=" << entryAct
              << " top_inner=[";
    for (std::size_t k = 0; k < innerRank.size() && k < 5; ++k) {
        if (k != 0) std::cout << ", ";
        std::cout << innerRank[k].second << ":" << innerRank[k].first;
    }
    std::cout << "] top_entry=[";
    for (std::size_t k = 0; k < entryRank.size() && k < 3; ++k) {
        if (k != 0) std::cout << ", ";
        std::cout << entryRank[k].second << ":" << entryRank[k].first;
    }
    std::cout << "] dup=" << dupPairs << " min_gap=" << std::scientific
              << std::setprecision(3) << minGap << std::defaultfloat;
    std::cout << " out_top=[";
    for (std::size_t k = 0; k < outRank.size() && k < 3; ++k) {
        if (k != 0) std::cout << ", ";
        std::cout << outRank[k].second << ":" << outRank[k].first;
    }
    std::cout << "] out_dup=" << outDupPairs << " out_gap=" << std::scientific
              << std::setprecision(3) << outMinGap << std::defaultfloat;
    if (cfg.emotionZone > 0) {
        struct Proj { int idx; float val; };
        std::vector<Proj> projs;
        for (int e = 0; e < cfg.emotionDirs; ++e) {
            double p = 0.0;
            for (int i = 0; i < cfg.emotionZone; ++i) {
                p += static_cast<double>(s.emotionDirs[static_cast<std::size_t>(e) * cfg.emotionZone + i]) *
                     static_cast<double>(s.out[static_cast<std::size_t>(i)].act);
            }
            projs.push_back(Proj{e, static_cast<float>(p)});
        }
        std::sort(projs.begin(), projs.end(), [](const Proj& a, const Proj& b) {
            const float aa = std::fabs(a.val), bb = std::fabs(b.val);
            if (aa != bb) return aa > bb;
            return a.idx < b.idx;
        });
        std::cout << " emo=[";
        const int emoShow = debug ? static_cast<int>(projs.size()) : std::min<int>(2, static_cast<int>(projs.size()));
        for (int k = 0; k < emoShow; ++k) {
            if (k != 0) std::cout << ", ";
            std::cout << kEmotionNames[projs[static_cast<std::size_t>(k)].idx] << ":"
                      << std::fixed << std::setprecision(4) << projs[static_cast<std::size_t>(k)].val;
        }
        std::cout << "]";
        if (debug) std::cout << " e_ma=" << std::fixed << std::setprecision(6) << s.eMa << " need=" << std::fixed << std::setprecision(6) << s.need;
    }
    if (debug) {
        std::size_t alive = 0;
        for (int i = 0; i < cfg.innerCount; ++i) {
            if (s.inner[static_cast<std::size_t>(i)].act > 1e-6f) ++alive;
        }
        double edgeGain = 0.0, edgeCount = 0.0;
        for (const Unit& u : s.inner) {
            for (const Edge& e : u.out) {
                edgeGain += static_cast<double>(e.sim);
                edgeCount += 1.0;
            }
        }
        float simMin = 1.0f, simMax = 0.0f;
        for (const Unit& u : s.inner) {
            for (const Edge& e : u.out) {
                if (e.sim < simMin) simMin = e.sim;
                if (e.sim > simMax) simMax = e.sim;
            }
        }
        std::size_t outAlive = 0;
        double outSum = 0.0, outEnergy = 0.0;
        for (const Unit& u : s.out) {
            outSum += static_cast<double>(u.act);
            outEnergy += static_cast<double>(u.act) * static_cast<double>(u.act);
            if (u.act > 1e-6f) ++outAlive;
        }
        double outSimSum = 0.0, outSimN = 0.0;
        for (const Edge& e : s.outConv) { outSimSum += e.sim; outSimN += 1.0; }
        for (const Edge& e : s.reflect) { outSimSum += e.sim; outSimN += 1.0; }
        std::cout << " [debug alive=" << alive
                  << " mean_sim=" << std::fixed << std::setprecision(3)
                  << (edgeCount > 0.0 ? edgeGain / edgeCount : 0.0)
                  << " sim_range=[" << simMin << "," << simMax << "]"
                  << " tick=" << s.globalTick
                  << " last_full=" << s.lastFullRefreshCount
                  << " last_dirty=" << s.lastDirtyRefreshCount
                  << " last_dirty_units=" << s.lastDirtyUnits
                  << " out_alive=" << outAlive
                  << " out_sum=" << outSum
                  << " out_energy=" << outEnergy
                  << " out_mean_sim=" << (outSimN > 0.0 ? outSimSum / outSimN : 0.0)
                  << "]";
    }
    std::cout << "\n";
    std::cout.flush();
}

struct Options {
    int stepsPerToken = 8;
    int idleTicks = 0;  // extra no-input ticks after EOF (default 0)
    std::uint64_t seed = 20250101ULL;
    bool quiet = false;
    bool debug = false;
    std::string statePath;
    bool webui = false;
    int webuiPort = 8765;
    int webuiEvery = 1;
    bool webuiExitOnEof = false;
    std::string wordVectorsPath;
    std::string vocabPath;
    std::string synonymsPath;
    std::string dumpInnerPath;
    int dumpAtTick = -1;
    bool dumpOut = false;
    Config cfg;
};

std::string makeWebuiSample(const State& s, const std::string& token) {
    const Config& cfg = s.cfg;
    double innerAct = 0.0, energy = 0.0, entryAct = 0.0;
    std::array<std::uint32_t, 16> hist{};
    std::vector<std::pair<float, int>> innerRank, outRank;
    innerRank.reserve(static_cast<std::size_t>(cfg.innerCount));
    outRank.reserve(static_cast<std::size_t>(cfg.outCount));
    for (int i = 0; i < cfg.innerCount; ++i) {
        const float a = s.inner[static_cast<std::size_t>(i)].act;
        innerAct += static_cast<double>(a);
        energy += static_cast<double>(a) * static_cast<double>(a);
        if (a > 1e-6f) innerRank.emplace_back(a, i);
        int b = static_cast<int>(a * 16.0f);
        if (b < 0) b = 0;
        if (b > 15) b = 15;
        ++hist[static_cast<std::size_t>(b)];
    }
    for (int i = 0; i < cfg.entryCount; ++i) {
        entryAct += static_cast<double>(s.entry[static_cast<std::size_t>(i)].act);
    }
    for (int o = 0; o < cfg.outCount; ++o) {
        const float a = s.out[static_cast<std::size_t>(o)].act;
        if (a > 1e-6f) outRank.emplace_back(a, o);
    }
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    std::sort(innerRank.begin(), innerRank.end(), cmp);
    std::sort(outRank.begin(), outRank.end(), cmp);

    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    std::string esc;
    for (char c : token) {
        if (c == '"' || c == '\\') { esc += '\\'; esc += c; }
        else if (c == '\n' || c == '\r' || c == '\t') esc += ' ';
        else if (static_cast<unsigned char>(c) < 0x20) esc += ' ';
        else esc += c;
    }
    os << "{\"tick\":" << s.globalTick;
    os << ",\"token\":\"" << esc << "\"";
    os << ",\"inner_act_sum\":" << innerAct;
    os << ",\"energy\":" << energy;
    os << ",\"entry_act\":" << entryAct;
    os << ",\"need\":" << s.need;
    os << ",\"e_ma\":" << s.eMa;
    os << ",\"top_inner\":[";
    for (std::size_t k = 0; k < innerRank.size() && k < 20; ++k) {
        if (k) os << ",";
        os << "{\"idx\":" << innerRank[k].second << ",\"act\":" << innerRank[k].first << "}";
    }
    os << "],\"top_out\":[";
    for (std::size_t k = 0; k < outRank.size() && k < 8; ++k) {
        if (k) os << ",";
        os << "{\"idx\":" << outRank[k].second << ",\"act\":" << outRank[k].first << "}";
    }
    os << "],\"emo\":[";
    for (int e = 0; e < cfg.emotionDirs; ++e) {
        double p = 0.0;
        for (int i = 0; i < cfg.emotionZone; ++i) {
            p += static_cast<double>(s.emotionDirs[static_cast<std::size_t>(e) * cfg.emotionZone + i]) *
                 static_cast<double>(s.out[static_cast<std::size_t>(i)].act);
        }
        if (e) os << ",";
        os << "{\"name\":\"" << kEmotionNames[e] << "\",\"proj\":" << p << "}";
    }
    os << "],\"hist\":[";
    for (int b = 0; b < 16; ++b) { if (b) os << ","; os << hist[static_cast<std::size_t>(b)]; }
    os << "]}";
    return os.str();
}

void printUsage(std::ostream& os) {
    os << "Usage: vector_mind [options]\n"
       << "  --steps-per-token N    ticks after each token (default 8)\n"
       << "  --idle-ticks N         extra no-input ticks after EOF (default 0)\n"
       << "  --seed S               random seed (default 20250101)\n"
       << "  --state PATH           load snapshot if it exists, save after each token\n"
       << "  --entry-count N        entry units (default 256)\n"
       << "  --inner-count N        interior units (default 2048)\n"
       << "  --dim N                vector dimension (default 32)\n"
       << "  --group-count N        interior groups (default 64)\n"
       << "  --inner-out-degree N   inner edges per unit (default 10)\n"
       << "  --entry-out-degree N   entry edges per unit (default 8)\n"
       << "  --top-k N              active units kept per tick (default 128)\n"
       << "  --out-count N          output slot units (default 256)\n"
       << "  --out-top-k N          output slots kept per tick (default 8)\n"
       << "  --out-fanout N         inner units gathered per out (default 256)\n"
       << "  --reflect-degree N     entry->out reflex edges per entry (default 4)\n"
       << "  --reflect-scale F      reflex weight scale, 0 disables (default 0.45)\n"
       << "  --emotion-zone N       out slots reserved for emotion directions (default 32, 0 disables)\n"
       << "  --emotion-dirs N       emotion direction count (default 8)\n"
       << "  --emotion-sparsity N   nonzero slots per emotion direction (default 12)\n"
       << "  --emotion-drift F      reserved; 0 = static directions (default 0)\n"
       << "  --fatigue-ema F        EMA coefficient for outMeanAct (default 0.01)\n"
       << "  --fatigue-gain F       fatigue tightening gain (default 10.0)\n"
       << "  --need-rise F          quiet-tick need rise rate (default 0.002)\n"
       << "  --need-decay F         input-tick need decay rate (default 0.05)\n"
       << "  --need-gain F          need modulation gain, 0 disables (default 0.5)\n"
       << "  --need-xref F          input energy reference for need decay (default 0.05)\n"
       << "  --sim-refresh-mode M   full | incremental (default incremental)\n"
       << "  --sim-eps E            per-unit change threshold for incremental refresh (default 1e-4)\n"
       << "  --sim-refresh-interval N  full refresh every N global ticks (default 4)\n"
       << "  --webui                start local read-only WebUI on 127.0.0.1:8765\n"
       << "  --webui-port N         WebUI port, 0 disables (default 8765)\n"
       << "  --webui-every N        sample every N ticks (default 1)\n"
       << "  --webui-exit-on-eof    exit after stdin EOF instead of serving\n"
       << "  --word-vectors PATH    word vector TSV (word<TAB>dim floats), optional\n"
       << "  --entry-topk N         entry units used by semantic router (default 32)\n"
       << "  --entry-power F        cosine weight exponent (default 2)\n"
       << "  --entry-scale F        max activation amplitude (default 0.95)\n"
       << "  --vocab PATH           word list path (optional)\n"
       << "  --synonyms PATH        synonym pairs TSV for tests (optional)\n"
       << "  --dump-inner PATH      write entry/inner activations after run (tests only)\n"
       << "  --dump-at-tick N       only dump when globalTick==N (-1 = end)\n"
       << "  --dump-out             also dump out slot activations\n"
       << "  --quiet                suppress per-token state summaries\n"
       << "  --debug                print extra per-token statistics\n"
       << "  --help                 show this help\n";
}

bool parseU64(const std::string& text, std::uint64_t& out) {
    if (text.empty()) return false;
    for (char c : text) if (c < '0' || c > '9') return false;
    errno = 0; char* end = nullptr;
    const unsigned long long v = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0') return false;
    out = static_cast<std::uint64_t>(v);
    return true;
}

bool parseIntArg(const std::string& text, int& out) {
    std::uint64_t v = 0;
    if (!parseU64(text, v) || v > 2147483647ULL) return false;
    out = static_cast<int>(v);
    return true;
}

bool parseFloatArg(const std::string& text, float& out) {
    if (text.empty()) return false;
    errno = 0; char* end = nullptr;
    const float v = std::strtof(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool validateConfig(const Config& c, std::string& err) {
    if (c.entryCount < 1) { err = "--entry-count must be >= 1"; return false; }
    if (c.innerCount < 2) { err = "--inner-count must be >= 2"; return false; }
    if (c.dim < kClusterCount) { err = "--dim must be >= 8"; return false; }
    if (c.groupCount < 1) { err = "--group-count must be >= 1"; return false; }
    if (c.innerCount % c.groupCount != 0) { err = "--group-count must divide --inner-count"; return false; }
    if (c.innerOutDegree < 1 || c.innerOutDegree > c.innerCount - 1) {
        err = "--inner-out-degree must be in [1, inner-count - 1]"; return false;
    }
    if (c.entryOutDegree < 1 || c.entryOutDegree > c.innerCount) {
        err = "--entry-out-degree must be in [1, inner-count]"; return false;
    }
    if (c.topK < 1 || c.topK > c.innerCount) { err = "--top-k must be in [1, inner-count]"; return false; }
    if (c.outCount < 1 || c.outCount > 65536) { err = "--out-count must be in [1, 65536]"; return false; }
    if (c.outTopK < 1 || c.outTopK > c.outCount) { err = "--out-top-k must be in [1, out-count]"; return false; }
    if (c.outFanout < 1 || c.outFanout > c.innerCount) { err = "--out-fanout must be in [1, inner-count]"; return false; }
    if (c.reflectDegree < 0 || c.reflectDegree > c.outCount) { err = "--reflect-degree must be in [0, out-count]"; return false; }
    if (!(c.reflectScale >= 0.0f) || c.reflectScale > 100.0f) { err = "--reflect-scale must be in [0, 100]"; return false; }
    if (c.emotionZone < 0 || c.emotionZone > c.outCount) { err = "--emotion-zone must be in [0, out-count]"; return false; }
    if (c.emotionDirs < 1 || c.emotionDirs > 8) { err = "--emotion-dirs must be in [1, 8]"; return false; }
    if (c.emotionZone > 0 && (c.emotionSparsity < 1 || c.emotionSparsity > c.emotionZone)) {
        err = "--emotion-sparsity must be in [1, emotion-zone]"; return false;
    }
    if (!(c.emotionDrift >= 0.0f)) { err = "--emotion-drift must be >= 0"; return false; }
    if (!(c.fatigueEma >= 0.0f) || c.fatigueEma > 1.0f) { err = "--fatigue-ema must be in [0, 1]"; return false; }
    if (!(c.fatigueGain >= 0.0f) || c.fatigueGain > 100.0f) { err = "--fatigue-gain must be in [0, 100]"; return false; }
    if (!(c.needRise >= 0.0f) || c.needRise > 1.0f) { err = "--need-rise must be in [0, 1]"; return false; }
    if (!(c.needDecay >= 0.0f) || c.needDecay > 1.0f) { err = "--need-decay must be in [0, 1]"; return false; }
    if (!(c.needGain >= 0.0f) || c.needGain > 10.0f) { err = "--need-gain must be in [0, 10]"; return false; }
    if (!(c.needXRef > 0.0f) || c.needXRef > 10.0f) { err = "--need-xref must be in (0, 10]"; return false; }
    if (c.simRefreshInterval < 1) { err = "--sim-refresh-interval must be >= 1"; return false; }
    if (c.entryTopK < 1) { err = "--entry-topk must be >= 1"; return false; }
    if (!(c.entryPower > 0.0f)) { err = "--entry-power must be > 0"; return false; }
    if (!(c.entryScale > 0.0f) || c.entryScale > 2.0f) { err = "--entry-scale must be in (0, 2]"; return false; }
    return true;
}

}  // namespace

bool readLineNonBlocking(std::string& out) {
    static std::string pending;
    char buf[4096];
    for (;;) {
        const std::size_t nl = pending.find('\n');
        if (nl != std::string::npos) {
            out = pending.substr(0, nl);
            pending.erase(0, nl + 1);
            return true;
        }
        pollfd pfd{0, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, 0);
        if (pr <= 0) return false;
        const ssize_t n = ::read(0, buf, sizeof(buf));
        if (n <= 0) return false;
        pending.append(buf, static_cast<std::size_t>(n));
        if (pending.size() > 65536) return false;
    }
}

void writeDump(const State& state, const Options& opt) {
    if (opt.dumpInnerPath.empty()) return;
    std::ofstream out(opt.dumpInnerPath);
    if (!out) return;
    for (int i = 0; i < state.cfg.entryCount; ++i) {
        out << state.entry[static_cast<std::size_t>(i)].act;
        if (i + 1 < state.cfg.entryCount) out << ' ';
    }
    out << "\n";
    for (int i = 0; i < state.cfg.innerCount; ++i) {
        out << state.inner[static_cast<std::size_t>(i)].act;
        if (i + 1 < state.cfg.innerCount) out << ' ';
    }
    out << "\n";
    if (opt.dumpOut) {
        for (int i = 0; i < state.cfg.outCount; ++i) {
            out << state.out[static_cast<std::size_t>(i)].act;
            if (i + 1 < state.cfg.outCount) out << ' ';
        }
        out << "\n";
    }
}

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quiet") { opt.quiet = true; continue; }
        if (arg == "--debug") { opt.debug = true; continue; }
        if (arg == "--help" || arg == "-h") { printUsage(std::cout); return 0; }
        auto matches = [&](const char* name) {
            const std::string n(name);
            return arg == n || arg.rfind(n + "=", 0) == 0;
        };
        auto takeValue = [&](const char* name, std::string& value) -> bool {
            const std::string n(name);
            if (arg == n) {
                if (i + 1 >= argc) return false;
                value = argv[++i];
                return true;
            }
            value = arg.substr(n.size() + 1);
            return true;
        };
        auto readInt = [&](const char* name, int& dst) -> bool {
            std::string value;
            if (!takeValue(name, value)) { std::cerr << "vector_mind: " << name << " needs a value\n"; return false; }
            if (!parseIntArg(value, dst)) { std::cerr << "vector_mind: invalid " << name << " value: " << value << "\n"; return false; }
            return true;
        };
        if (matches("--word-vectors")) {
            std::string value;
            if (!takeValue("--word-vectors", value)) { std::cerr << "vector_mind: --word-vectors needs a path\n"; return 2; }
            opt.wordVectorsPath = value;
            continue;
        }
        if (matches("--entry-topk")) { int n = 0; if (!readInt("--entry-topk", n) || n < 1) { std::cerr << "vector_mind: invalid --entry-topk\n"; return 2; } opt.cfg.entryTopK = n; continue; }
        if (matches("--entry-power")) { std::string value; if (!takeValue("--entry-power", value)) { std::cerr << "vector_mind: --entry-power needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d <= 0 || d > 16) { std::cerr << "vector_mind: invalid --entry-power\n"; return 2; } opt.cfg.entryPower = d; continue; }
        if (matches("--entry-scale")) { std::string value; if (!takeValue("--entry-scale", value)) { std::cerr << "vector_mind: --entry-scale needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d <= 0 || d > 2) { std::cerr << "vector_mind: invalid --entry-scale\n"; return 2; } opt.cfg.entryScale = d; continue; }
        if (matches("--vocab")) {
            std::string value;
            if (!takeValue("--vocab", value)) { std::cerr << "vector_mind: --vocab needs a path\n"; return 2; }
            opt.vocabPath = value;
            continue;
        }
        if (matches("--synonyms")) {
            std::string value;
            if (!takeValue("--synonyms", value)) { std::cerr << "vector_mind: --synonyms needs a path\n"; return 2; }
            opt.synonymsPath = value;
            continue;
        }
        if (matches("--dump-inner")) {
            std::string value;
            if (!takeValue("--dump-inner", value)) { std::cerr << "vector_mind: --dump-inner needs a path\n"; return 2; }
            opt.dumpInnerPath = value;
            continue;
        }
        if (matches("--dump-at-tick")) {
            int n = 0;
            if (!readInt("--dump-at-tick", n) || n < 0) { std::cerr << "vector_mind: invalid --dump-at-tick\n"; return 2; }
            opt.dumpAtTick = n;
            continue;
        }
        if (matches("--dump-out")) { opt.dumpOut = true; continue; }
        if (arg == "--webui") { opt.webui = true; continue; }
        if (arg == "--webui-exit-on-eof") { opt.webuiExitOnEof = true; continue; }
        if (matches("--webui-port")) {
            std::string value;
            if (!takeValue("--webui-port", value)) { std::cerr << "vector_mind: --webui-port needs a value\n"; return 2; }
            int n = 0;
            if (!parseIntArg(value, n) || n < 0 || n > 65535) { std::cerr << "vector_mind: invalid --webui-port value\n"; return 2; }
            opt.webuiPort = n;
            if (n == 0) opt.webui = false;
            continue;
        }
        if (matches("--webui-every")) {
            std::string value;
            if (!takeValue("--webui-every", value)) { std::cerr << "vector_mind: --webui-every needs a value\n"; return 2; }
            int n = 0;
            if (!parseIntArg(value, n) || n < 1) { std::cerr << "vector_mind: invalid --webui-every value\n"; return 2; }
            opt.webuiEvery = n;
            continue;
        }
        if (matches("--steps-per-token")) {
            int n = 0;
            if (!readInt("--steps-per-token", n) || n < 1 || n > 1000000) {
                if (n < 1 || n > 1000000) std::cerr << "vector_mind: invalid --steps-per-token value\n";
                return 2;
            }
            opt.stepsPerToken = n;
            continue;
        }
        if (matches("--idle-ticks")) {
            int n = 0;
            if (!readInt("--idle-ticks", n) || n < 0 || n > 1000000) {
                std::cerr << "vector_mind: invalid --idle-ticks value\n";
                return 2;
            }
            opt.idleTicks = n;
            continue;
        }
        if (matches("--seed")) {
            std::string value;
            if (!takeValue("--seed", value)) { std::cerr << "vector_mind: --seed needs a value\n"; return 2; }
            std::uint64_t s = 0;
            if (!parseU64(value, s)) { std::cerr << "vector_mind: invalid --seed value: " << value << "\n"; return 2; }
            opt.seed = s;
            continue;
        }
        if (matches("--state")) {
            std::string value;
            if (!takeValue("--state", value)) { std::cerr << "vector_mind: --state needs a path\n"; return 2; }
            if (value.empty()) { std::cerr << "vector_mind: --state path must not be empty\n"; return 2; }
            opt.statePath = value;
            continue;
        }
        if (matches("--entry-count")) { if (!readInt("--entry-count", opt.cfg.entryCount)) return 2; continue; }
        if (matches("--inner-count")) { if (!readInt("--inner-count", opt.cfg.innerCount)) return 2; continue; }
        if (matches("--dim")) { if (!readInt("--dim", opt.cfg.dim)) return 2; continue; }
        if (matches("--group-count")) { if (!readInt("--group-count", opt.cfg.groupCount)) return 2; continue; }
        if (matches("--inner-out-degree")) { if (!readInt("--inner-out-degree", opt.cfg.innerOutDegree)) return 2; continue; }
        if (matches("--entry-out-degree")) { if (!readInt("--entry-out-degree", opt.cfg.entryOutDegree)) return 2; continue; }
        if (matches("--top-k")) { if (!readInt("--top-k", opt.cfg.topK)) return 2; continue; }
        if (matches("--out-count")) { if (!readInt("--out-count", opt.cfg.outCount)) return 2; continue; }
        if (matches("--out-top-k")) { if (!readInt("--out-top-k", opt.cfg.outTopK)) return 2; continue; }
        if (matches("--out-fanout")) { if (!readInt("--out-fanout", opt.cfg.outFanout)) return 2; continue; }
        if (matches("--reflect-degree")) { if (!readInt("--reflect-degree", opt.cfg.reflectDegree)) return 2; continue; }
        if (matches("--reflect-scale")) {
            std::string value;
            if (!takeValue("--reflect-scale", value)) { std::cerr << "vector_mind: --reflect-scale needs a value\n"; return 2; }
            float sc = 0.0f;
            if (!parseFloatArg(value, sc) || sc < 0.0f) { std::cerr << "vector_mind: invalid --reflect-scale value: " << value << "\n"; return 2; }
            opt.cfg.reflectScale = sc;
            continue;
        }
        if (matches("--emotion-zone")) { if (!readInt("--emotion-zone", opt.cfg.emotionZone)) return 2; continue; }
        if (matches("--emotion-dirs")) { if (!readInt("--emotion-dirs", opt.cfg.emotionDirs)) return 2; continue; }
        if (matches("--emotion-sparsity")) { if (!readInt("--emotion-sparsity", opt.cfg.emotionSparsity)) return 2; continue; }
        if (matches("--emotion-drift")) { std::string value; if (!takeValue("--emotion-drift", value)) { std::cerr << "vector_mind: --emotion-drift needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d < 0) { std::cerr << "vector_mind: invalid --emotion-drift value: " << value << "\n"; return 2; } opt.cfg.emotionDrift = d; continue; }
        if (matches("--fatigue-ema")) { std::string value; if (!takeValue("--fatigue-ema", value)) { std::cerr << "vector_mind: --fatigue-ema needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d < 0 || d > 1) { std::cerr << "vector_mind: invalid --fatigue-ema value: " << value << "\n"; return 2; } opt.cfg.fatigueEma = d; continue; }
        if (matches("--fatigue-gain")) { std::string value; if (!takeValue("--fatigue-gain", value)) { std::cerr << "vector_mind: --fatigue-gain needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d < 0 || d > 100) { std::cerr << "vector_mind: invalid --fatigue-gain value: " << value << "\n"; return 2; } opt.cfg.fatigueGain = d; continue; }
        if (matches("--need-rise")) { std::string value; if (!takeValue("--need-rise", value)) { std::cerr << "vector_mind: --need-rise needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d < 0 || d > 1) { std::cerr << "vector_mind: invalid --need-rise value: " << value << "\n"; return 2; } opt.cfg.needRise = d; continue; }
        if (matches("--need-decay")) { std::string value; if (!takeValue("--need-decay", value)) { std::cerr << "vector_mind: --need-decay needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d < 0 || d > 1) { std::cerr << "vector_mind: invalid --need-decay value: " << value << "\n"; return 2; } opt.cfg.needDecay = d; continue; }
        if (matches("--need-gain")) { std::string value; if (!takeValue("--need-gain", value)) { std::cerr << "vector_mind: --need-gain needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d < 0 || d > 10) { std::cerr << "vector_mind: invalid --need-gain value: " << value << "\n"; return 2; } opt.cfg.needGain = d; continue; }
        if (matches("--need-xref")) { std::string value; if (!takeValue("--need-xref", value)) { std::cerr << "vector_mind: --need-xref needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(value, d) || d <= 0 || d > 10) { std::cerr << "vector_mind: invalid --need-xref value: " << value << "\n"; return 2; } opt.cfg.needXRef = d; continue; }
        if (matches("--sim-refresh-mode")) {
            std::string value;
            if (!takeValue("--sim-refresh-mode", value)) { std::cerr << "vector_mind: --sim-refresh-mode needs a value\n"; return 2; }
            if (value == "full") opt.cfg.simIncremental = false;
            else if (value == "incremental") opt.cfg.simIncremental = true;
            else { std::cerr << "vector_mind: invalid --sim-refresh-mode value: " << value << " (full|incremental)\n"; return 2; }
            continue;
        }
        if (matches("--sim-eps")) {
            std::string value;
            if (!takeValue("--sim-eps", value)) { std::cerr << "vector_mind: --sim-eps needs a value\n"; return 2; }
            float e = 0.0f;
            if (!parseFloatArg(value, e) || e < 0.0f) { std::cerr << "vector_mind: invalid --sim-eps value: " << value << "\n"; return 2; }
            opt.cfg.simEps = e;
            continue;
        }
        if (matches("--sim-refresh-interval")) {
            int n = 0;
            if (!readInt("--sim-refresh-interval", n)) return 2;
            if (n < 1) { std::cerr << "vector_mind: --sim-refresh-interval must be >= 1\n"; return 2; }
            opt.cfg.simRefreshInterval = n;
            continue;
        }
        std::cerr << "vector_mind: unknown argument: " << arg << "\n";
        printUsage(std::cerr);
        return 2;
    }

    std::string cfgErr;
    if (!validateConfig(opt.cfg, cfgErr)) { std::cerr << "vector_mind: " << cfgErr << "\n"; return 2; }

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::optional<State> loaded;
    if (!opt.statePath.empty()) {
        std::string err;
        const LoadStatus st = loadStateSnapshot(opt.statePath, opt.cfg, loaded, err);
        if (st == LoadStatus::Error) { std::cerr << "vector_mind: " << err << "\n"; return 1; }
    }
    WordVectors wordVecs;
    if (!opt.wordVectorsPath.empty()) {
        std::string werr;
        if (!wordVecs.load(opt.wordVectorsPath, opt.cfg.dim, werr)) {
            std::cerr << "vector_mind: " << werr << "\n";
            return 1;
        }
    }
    State state = loaded ? std::move(*loaded) : State(opt.cfg, opt.seed);
    if (!opt.wordVectorsPath.empty()) state.wordVectors = &wordVecs;
    WebUI webui;
    if (opt.webui && opt.webuiPort > 0) {
        webui.every = opt.webuiEvery;
        if (!webui.start(opt.webuiPort)) {
            std::cerr << "vector_mind: cannot start WebUI on 127.0.0.1:" << opt.webuiPort << "\n";
            return 1;
        }
        std::cerr << "vector_mind: WebUI on http://127.0.0.1:" << opt.webuiPort << "/\n";
    }
    std::string token;
    std::size_t tokenNo = state.tokenCount;
    auto sample = [&](const std::string& tok) {
        if (opt.webui && opt.webuiEvery > 0 && (state.globalTick % static_cast<std::uint64_t>(opt.webuiEvery)) == 0) {
            webui.record(makeWebuiSample(state, tok));
        }
    };
    auto feed = [&](const std::string& tok) {
        ++tokenNo;
        injectToken(state, tok);
        if (opt.dumpAtTick == 0) writeDump(state, opt);
        if (!(opt.webui && webui.paused)) {
            for (int t = 0; t < opt.stepsPerToken; ++t) {
                tick(state);
                sample(tok);
                if (opt.dumpAtTick >= 0 && static_cast<int>(state.globalTick) == opt.dumpAtTick) writeDump(state, opt);
            }
        }
        state.tokenCount = tokenNo;
        if (!opt.statePath.empty()) {
            std::string err;
            if (!saveStateSnapshot(opt.statePath, state, err)) { std::cerr << "vector_mind: " << err << "\n"; std::exit(1); }
        }
        if (!opt.quiet) printSummary(state, tok, tokenNo, opt.debug);
    };
    if (opt.webui) {
        std::string line;
        bool eof = false;
        while (!eof) {
            webui.poll(state, opt.cfg);
            if (readLineNonBlocking(line)) {
                std::istringstream iss(line);
                while (iss >> token) feed(token);
            } else {
                if (::poll(nullptr, 0, 20) < 0) break;
                struct pollfd pfd{0, POLLIN, 0};
                if (::poll(&pfd, 1, 20) > 0 && (pfd.revents & POLLHUP)) eof = true;
            }
        }
        if (!opt.webuiExitOnEof) {
            for (;;) {
                webui.poll(state, opt.cfg);
                ::poll(nullptr, 0, 50);
            }
        }
    } else {
        while (std::cin >> token) feed(token);
    }
    if (!opt.dumpInnerPath.empty() && opt.dumpAtTick < 0) writeDump(state, opt);
    if (opt.idleTicks > 0) {
        for (int t = 0; t < opt.idleTicks; ++t) { tick(state); sample("(idle)"); }
        if (!opt.statePath.empty()) {
            std::string err;
            if (!saveStateSnapshot(opt.statePath, state, err)) { std::cerr << "vector_mind: " << err << "\n"; return 1; }
        }
        if (!opt.quiet) printSummary(state, "(idle)", tokenNo, opt.debug);
    }
    return 0;
}
