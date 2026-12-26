// vector_mind_gpu: CUDA implementation of the vector_mind prototype.
// CPU parity target: same Config, Rng, routeKey, hash, tieJitter and tick
// semantics as main.cpp; floats may differ at the last bit because warp
// reductions and vector norms reorder additions.
//
// Layout: SoA arrays on device; inner edge table is a flat array with fixed
// out-degree (edge e: src = e / deg). An in-CSR (inStart/inFrom/inEdgeIdx)
// is built once on host for deterministic gather accumulation (no atomics).
#include <cuda_runtime.h>
#include <cub/cub.cuh>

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
#include <iostream>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <fstream>
#include <functional>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sstream>
#include <unordered_map>
#include "webui_page.h"

namespace {

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "vector_mind_gpu: CUDA error %s at %s:%d\n", \
                     cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

struct Config {
    int entryCount = 256;
    int innerCount = 2048;
    int dim = 32;
    int innerOutDegree = 10;
    int entryOutDegree = 8;
    int groupCount = 64;
    int topK = 128;
    bool simIncremental = true;
    float simEps = 1.0e-4f;
    int simRefreshInterval = 4;
    int outCount = 256;
    int outTopK = 8;
    int outFanout = 256;
    int reflectDegree = 4;
    float reflectScale = 0.45f;
    int emotionZone = 32;
    int emotionDirs = 8;
    int emotionSparsity = 12;
    float emotionDrift = 0.0f;
    float fatigueEma = 0.01f;
    float fatigueGain = 10.0f;
    float needRise = 0.002f;
    float needDecay = 0.05f;
    float needGain = 0.5f;
    float needXRef = 0.05f;
    int entryTopK = 32;
    float entryPower = 2.0f;
    float entryScale = 0.95f;
    int groupSize() const { return innerCount / groupCount; }
    int outGroupCount() const { return outCount >= 8 ? 8 : outCount; }
    int outGroupSize() const { return outCount / outGroupCount(); }
};

constexpr int kClusterCount = 8;
constexpr float kClusterNoise = 0.04f;
constexpr float kEntryMaxAct = 2.0f;
constexpr float kSoftSat = 0.2f;
constexpr float kGain = 0.9f;
constexpr float kThreshold = 0.02f;
constexpr float kLateral = 0.4f;
constexpr float kTieEps = 1.0e-3f;
constexpr float kTopGapEps = 1.0e-4f;
constexpr float kLrPlusInner = 0.02f;
constexpr float kLrPlusEntry = 0.008f;
constexpr float kLrMinus = 0.0008f;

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

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::uint64_t routeKey(const std::string& token) {
    static const char* const vocab[] = {"我", "你", "好", "不", "记忆", "性格", "等待", "输入"};
    for (int i = 0; i < 8; ++i) {
        if (token == vocab[i]) {
            return 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(i + 1) + 0xA0761D6478BD642FULL;
        }
    }
    return fnv1a(token) ^ 0xE7037ED1A0B428DBULL;
}

__device__ std::uint64_t d_mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ float d_tieJitter(int unit, std::uint64_t tickNo) {
    const std::uint64_t h = d_mix64(static_cast<std::uint64_t>(unit) * 0x9E3779B97F4A7C15ULL +
                                    tickNo * 0xBF58476D1CE4E5B9ULL);
    const float u = static_cast<float>((h >> 40) & 0xFFFFFFULL) / static_cast<float>(1u << 24);
    return kTieEps * (2.0f * u - 1.0f);
}

__device__ std::uint64_t d_rngNext(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ float d_rngUniform(std::uint64_t& state, float lo, float hi) {
    const double u = static_cast<double>(d_rngNext(state) >> 11) * (1.0 / 9007199254740992.0);
    return lo + static_cast<float>(u) * (hi - lo);
}

__device__ int d_rngBelow(std::uint64_t& state, int n) {
    return static_cast<int>(d_rngNext(state) % static_cast<std::uint64_t>(n));
}

__device__ float d_cosSim(const float* a, const float* b, int dim) {
    double dot = 0.0;
    for (int d = 0; d < dim; ++d) dot += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    float c = static_cast<float>(dot);
    if (c < -1.0f) c = -1.0f;
    if (c > 1.0f) c = 1.0f;
    return 0.5f + 0.5f * c;
}

// ---------------- host-side init mirroring main.cpp -------------------
struct HostData {
    std::vector<float> entryV, entryBase, entryAct, entryDecay, entryRestore;
    std::vector<float> innerV, innerBase, innerAct, innerDecay, innerRestore;
    std::vector<float> outV, outBase, outAct, outDecay, outRestore;
    std::vector<int> innerTo;
    std::vector<float> innerW, innerSim;
    std::vector<int> inStart, inFrom, inEdgeIdx;
    std::vector<int> entryTo;
    std::vector<float> entryW, entrySim;
    std::vector<int> eInStart, eInFrom, eInEdgeIdx;
    // Reflex arc: entry -> out, flat by entry, reflectDegree edges each.
    std::vector<int> reflectTo;
    std::vector<float> reflectW, reflectSim;
    std::vector<int> rInStart, rInFrom, rInEdgeIdx;
    // Cortical convergence: out gathers outFanout inner targets.
    // outConvTo is flat by out; cInStart/cInFrom/cInEdgeIdx is the in-CSR
    // over inner targets (gather order = increasing inner index).
    std::vector<int> outConvTo;
    std::vector<float> outConvW, outConvSim;
    std::vector<int> cInStart, cInFrom, cInEdgeIdx;
    std::vector<float> emotionDirs;  // [emotionDirs * emotionZone] f32
    double eMa = 0.0;
    double need = 0.0;
};

// Rebuild the gather (in-CSR) indexes from the out-edge tables. Edge order
// is increasing source index, matching CPU accumulation order. This is
// derived data and is never stored in a snapshot.
void buildIncoming(const Config& cfg, HostData& h) {
    const int N = cfg.innerCount;
    const int E = cfg.entryCount;
    const int deg = cfg.innerOutDegree;
    const int edeg = cfg.entryOutDegree;
    h.inStart.assign(static_cast<std::size_t>(N) + 1, 0);
    for (std::size_t e = 0; e < h.innerTo.size(); ++e) ++h.inStart[static_cast<std::size_t>(h.innerTo[e]) + 1];
    for (int i = 0; i < N; ++i) h.inStart[static_cast<std::size_t>(i) + 1] += h.inStart[static_cast<std::size_t>(i)];
    h.inFrom.resize(h.innerTo.size());
    h.inEdgeIdx.resize(h.innerTo.size());
    {
        std::vector<int> cur = h.inStart;
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < deg; ++k) {
                const std::size_t e = static_cast<std::size_t>(i) * deg + k;
                const int to = h.innerTo[e];
                const int pos = cur[static_cast<std::size_t>(to)]++;
                h.inFrom[static_cast<std::size_t>(pos)] = i;
                h.inEdgeIdx[static_cast<std::size_t>(pos)] = static_cast<int>(e);
            }
        }
    }
    h.eInStart.assign(static_cast<std::size_t>(N) + 1, 0);
    for (std::size_t e = 0; e < h.entryTo.size(); ++e) ++h.eInStart[static_cast<std::size_t>(h.entryTo[e]) + 1];
    for (int i = 0; i < N; ++i) h.eInStart[static_cast<std::size_t>(i) + 1] += h.eInStart[static_cast<std::size_t>(i)];
    h.eInFrom.resize(h.entryTo.size());
    h.eInEdgeIdx.resize(h.entryTo.size());
    {
        std::vector<int> cur = h.eInStart;
        for (int i = 0; i < E; ++i) {
            for (int k = 0; k < edeg; ++k) {
                const std::size_t e = static_cast<std::size_t>(i) * edeg + k;
                const int to = h.entryTo[e];
                const int pos = cur[static_cast<std::size_t>(to)]++;
                h.eInFrom[static_cast<std::size_t>(pos)] = i;
                h.eInEdgeIdx[static_cast<std::size_t>(pos)] = static_cast<int>(e);
            }
        }
    }
    // Reflex in-CSR over out targets.
    h.rInStart.assign(static_cast<std::size_t>(cfg.outCount) + 1, 0);
    for (std::size_t e = 0; e < h.reflectTo.size(); ++e) ++h.rInStart[static_cast<std::size_t>(h.reflectTo[e]) + 1];
    for (int i = 0; i < cfg.outCount; ++i) h.rInStart[static_cast<std::size_t>(i) + 1] += h.rInStart[static_cast<std::size_t>(i)];
    h.rInFrom.resize(h.reflectTo.size());
    h.rInEdgeIdx.resize(h.reflectTo.size());
    {
        std::vector<int> cur = h.rInStart;
        for (int i = 0; i < cfg.entryCount; ++i) {
            for (int k = 0; k < cfg.reflectDegree; ++k) {
                const std::size_t e = static_cast<std::size_t>(i) * cfg.reflectDegree + k;
                const int to = h.reflectTo[e];
                const int pos = cur[static_cast<std::size_t>(to)]++;
                h.rInFrom[static_cast<std::size_t>(pos)] = i;
                h.rInEdgeIdx[static_cast<std::size_t>(pos)] = static_cast<int>(e);
            }
        }
    }
    // Convergence in-CSR over inner targets: each entry is one outConv edge.
    h.cInStart.assign(static_cast<std::size_t>(cfg.innerCount) + 1, 0);
    for (std::size_t e = 0; e < h.outConvTo.size(); ++e) ++h.cInStart[static_cast<std::size_t>(h.outConvTo[e]) + 1];
    for (int i = 0; i < cfg.innerCount; ++i) h.cInStart[static_cast<std::size_t>(i) + 1] += h.cInStart[static_cast<std::size_t>(i)];
    h.cInFrom.resize(h.outConvTo.size());
    h.cInEdgeIdx.resize(h.outConvTo.size());
    {
        std::vector<int> cur = h.cInStart;
        for (int o = 0; o < cfg.outCount; ++o) {
            for (int k = 0; k < cfg.outFanout; ++k) {
                const std::size_t e = static_cast<std::size_t>(o) * cfg.outFanout + k;
                const int to = h.outConvTo[e];
                const int pos = cur[static_cast<std::size_t>(to)]++;
                h.cInFrom[static_cast<std::size_t>(pos)] = o;
                h.cInEdgeIdx[static_cast<std::size_t>(pos)] = static_cast<int>(e);
            }
        }
    }
}

void buildHostData(const Config& cfg, std::uint64_t seed, HostData& h) {
    const int N = cfg.innerCount;
    const int D = cfg.dim;
    const int E = cfg.entryCount;
    const int deg = cfg.innerOutDegree;
    const int edeg = cfg.entryOutDegree;
    Rng rng(seed);

    std::vector<std::vector<float>> clusterBases(
        static_cast<std::size_t>(kClusterCount), std::vector<float>(static_cast<std::size_t>(D), 0.0f));
    for (int cl = 0; cl < kClusterCount; ++cl) {
        std::vector<float> b(static_cast<std::size_t>(D), 0.0f);
        for (;;) {
            for (int d = 0; d < D; ++d) b[d] = rng.uniform(-1.0f, 1.0f);
            for (int p = 0; p < cl; ++p) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<double>(b[d]) * static_cast<double>(clusterBases[p][d]);
                }
                const float f = static_cast<float>(dot);
                for (int d = 0; d < D; ++d) b[d] -= f * clusterBases[p][d];
            }
            double n2 = 0.0;
            for (int d = 0; d < D; ++d) n2 += static_cast<double>(b[d]) * static_cast<double>(b[d]);
            if (n2 > 1e-8) {
                const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                for (int d = 0; d < D; ++d) clusterBases[cl][d] = b[d] * inv;
                break;
            }
        }
    }

    auto initUnit = [&](std::vector<float>& v, std::vector<float>& base, int cluster,
                        float decayLo, float decayHi, float restoreLo, float restoreHi,
                        float& decay, float& restore) {
        base.assign(static_cast<std::size_t>(D), 0.0f);
        v.assign(static_cast<std::size_t>(D), 0.0f);
        double n2 = 0.0;
        for (int d = 0; d < D; ++d) {
            base[d] = clusterBases[cluster][d] + rng.uniform(-kClusterNoise, kClusterNoise);
            n2 += static_cast<double>(base[d]) * static_cast<double>(base[d]);
        }
        if (n2 < 1e-12) {
            for (int d = 0; d < D; ++d) base[d] = clusterBases[cluster][d];
            n2 = 1.0;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (int d = 0; d < D; ++d) {
            base[d] *= inv;
            v[d] = base[d];
        }
        decay = rng.uniform(decayLo, decayHi);
        restore = rng.uniform(restoreLo, restoreHi);
    };

    auto initLayer = [&](int count, std::vector<float>& V, std::vector<float>& Base,
                         std::vector<float>& Act, std::vector<float>& Decay, std::vector<float>& Restore,
                         float dl, float dh, float rl, float rh) {
        V.assign(static_cast<std::size_t>(count) * static_cast<std::size_t>(D), 0.0f);
        Base.assign(static_cast<std::size_t>(count) * static_cast<std::size_t>(D), 0.0f);
        Act.assign(static_cast<std::size_t>(count), 0.0f);
        Decay.assign(static_cast<std::size_t>(count), 0.0f);
        Restore.assign(static_cast<std::size_t>(count), 0.0f);
        for (int i = 0; i < count; ++i) {
            std::vector<float> v, base;
            initUnit(v, base, i % kClusterCount, dl, dh, rl, rh, Decay[i], Restore[i]);
            for (int d = 0; d < D; ++d) {
                V[static_cast<std::size_t>(i) * D + d] = v[d];
                Base[static_cast<std::size_t>(i) * D + d] = base[d];
            }
        }
    };

    initLayer(E, h.entryV, h.entryBase, h.entryAct, h.entryDecay, h.entryRestore, 0.93f, 0.97f, 0.95f, 0.99f);
    initLayer(N, h.innerV, h.innerBase, h.innerAct, h.innerDecay, h.innerRestore, 0.88f, 0.94f, 0.97f, 0.995f);

    h.innerTo.resize(static_cast<std::size_t>(N) * deg);
    h.innerW.resize(static_cast<std::size_t>(N) * deg);
    std::vector<int> picked;
    for (int i = 0; i < N; ++i) {
        picked.assign(static_cast<std::size_t>(deg), -1);
        int count = 0;
        while (count < deg) {
            const int to = rng.below(N);
            if (to == i) continue;
            bool dup = false;
            for (int k = 0; k < count; ++k) {
                if (picked[static_cast<std::size_t>(k)] == to) { dup = true; break; }
            }
            if (dup) continue;
            picked[static_cast<std::size_t>(count++)] = to;
            const std::size_t e = static_cast<std::size_t>(i) * deg + (count - 1);
            h.innerTo[e] = to;
            h.innerW[e] = rng.uniform(0.20f, 0.55f);
        }
    }
    h.entryTo.resize(static_cast<std::size_t>(E) * edeg);
    h.entryW.resize(static_cast<std::size_t>(E) * edeg);
    for (int i = 0; i < E; ++i) {
        picked.assign(static_cast<std::size_t>(edeg), -1);
        int count = 0;
        while (count < edeg) {
            const int to = rng.below(N);
            bool dup = false;
            for (int k = 0; k < count; ++k) {
                if (picked[static_cast<std::size_t>(k)] == to) { dup = true; break; }
            }
            if (dup) continue;
            picked[static_cast<std::size_t>(count++)] = to;
            const std::size_t e = static_cast<std::size_t>(i) * edeg + (count - 1);
            h.entryTo[e] = to;
            h.entryW[e] = rng.uniform(0.25f, 0.60f);
        }
    }
    // Output boundary layer units and edges, initialized after the inner and
    // entry topology so the existing RNG stream is unchanged.
    initLayer(cfg.outCount, h.outV, h.outBase, h.outAct, h.outDecay, h.outRestore, 0.90f, 0.96f, 0.97f, 0.995f);
    const int OC = cfg.outCount;
    const int R = cfg.reflectDegree;
    const int F = cfg.outFanout;
    h.reflectTo.resize(static_cast<std::size_t>(E) * R);
    h.reflectW.resize(static_cast<std::size_t>(E) * R);
    h.reflectSim.assign(static_cast<std::size_t>(E) * R, 0.5f);
    for (int i = 0; i < E; ++i) {
        picked.assign(static_cast<std::size_t>(R), -1);
        int count = 0;
        while (count < R) {
            const int to = rng.below(OC);
            bool dup = false;
            for (int k = 0; k < count; ++k) {
                if (picked[static_cast<std::size_t>(k)] == to) { dup = true; break; }
            }
            if (dup) continue;
            picked[static_cast<std::size_t>(count++)] = to;
            const std::size_t e = static_cast<std::size_t>(i) * R + (count - 1);
            h.reflectTo[e] = to;
            h.reflectW[e] = rng.uniform(0.15f, 0.35f);
        }
    }
    h.outConvTo.resize(static_cast<std::size_t>(OC) * F);
    h.outConvW.resize(static_cast<std::size_t>(OC) * F);
    h.outConvSim.assign(static_cast<std::size_t>(OC) * F, 0.5f);
    for (int o = 0; o < OC; ++o) {
        picked.assign(static_cast<std::size_t>(F), -1);
        int count = 0;
        while (count < F) {
            const int to = rng.below(N);
            bool dup = false;
            for (int k = 0; k < count; ++k) {
                if (picked[static_cast<std::size_t>(k)] == to) { dup = true; break; }
            }
            if (dup) continue;
            picked[static_cast<std::size_t>(count++)] = to;
            const std::size_t e = static_cast<std::size_t>(o) * F + (count - 1);
            h.outConvTo[e] = to;
            h.outConvW[e] = rng.uniform(0.05f, 0.25f);
        }
    }

    // in-CSR for inner edges (built in increasing source order).
    buildIncoming(cfg, h);
    // Emotion directions: independent deterministic RNG stream, stored in
    // snapshots; never recomputed on load.
    if (cfg.emotionZone > 0) {
        std::uint64_t rseed = seed ^ 0xA5A5A5A5A5A5A5A5ULL;
        rseed += 0x9E3779B97F4A7C15ULL;
        rseed = (rseed ^ (rseed >> 30)) * 0xBF58476D1CE4E5B9ULL;
        rseed = (rseed ^ (rseed >> 27)) * 0x94D049BB133111EBULL;
        rseed ^= (rseed >> 31);
        Rng erng(rseed);
        h.emotionDirs.assign(static_cast<std::size_t>(cfg.emotionDirs) * cfg.emotionZone, 0.0f);
        std::vector<int> pick;
        for (int e = 0; e < cfg.emotionDirs; ++e) {
            pick.clear();
            for (int k = 0; k < cfg.emotionSparsity; ++k) {
                int slot = erng.below(cfg.emotionZone);
                bool dup = false;
                for (int prev = 0; prev < k; ++prev) if (pick[static_cast<std::size_t>(prev)] == slot) { dup = true; break; }
                while (dup) {
                    slot = (slot + 1) % cfg.emotionZone;
                    dup = false;
                    for (int prev = 0; prev < k; ++prev) if (pick[static_cast<std::size_t>(prev)] == slot) { dup = true; break; }
                }
                pick.push_back(slot);
            }
            double n2 = 0.0;
            for (int k = 0; k < cfg.emotionSparsity; ++k) {
                const float amp = (erng.below(2) == 0) ? erng.uniform(0.25f, 1.0f)
                                                      : -erng.uniform(0.25f, 1.0f);
                h.emotionDirs[static_cast<std::size_t>(e) * cfg.emotionZone + pick[static_cast<std::size_t>(k)]] = amp;
                n2 += static_cast<double>(amp) * static_cast<double>(amp);
            }
            if (n2 > 1e-12) {
                const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                for (int k = 0; k < cfg.emotionSparsity; ++k) {
                    h.emotionDirs[static_cast<std::size_t>(e) * cfg.emotionZone + pick[static_cast<std::size_t>(k)]] *= inv;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// State snapshot: identical binary layout to the CPU build (see main.cpp).
// magic "VMIND002", version 2, endian marker, topology counts, per-section
// byte lengths, CRC32 over the whole file with the crc32 field zeroed.
// payload: entry units | inner units | out units |
//          entry edges | inner edges | reflex edges | convergence edges;
//   unit = v[dim] f32, base[dim] f32, act f32, decay f32, restore f32
//   edge = to u32, w f32, sim f32
// In-CSR (inStart/inFrom/inEdgeIdx, eInStart/eInFrom/eInEdgeIdx) is derived
// from edge targets and is rebuilt on load, never stored.
// ---------------------------------------------------------------------------
// ------------------------------ GPU WebUI -------------------------------
// Optional local read-only HTTP server (127.0.0.1 only, no deps).
struct GpuWebUI {
    int listenFd = -1;
    int port = 0;
    int every = 1;
    bool paused = false;
    std::vector<std::string> ring;
    std::size_t ringCap = 512;

    ~GpuWebUI() { close(); }
    void close() { if (listenFd >= 0) { ::close(listenFd); listenFd = -1; } }

    bool start(int p) {
        port = p;
        listenFd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (listenFd < 0) return false;
        int one = 1;
        ::setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<std::uint16_t>(port));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::bind(listenFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(listenFd); listenFd = -1; return false;
        }
        if (::listen(listenFd, 16) != 0) { ::close(listenFd); listenFd = -1; return false; }
        return true;
    }

    void record(const std::string& json) {
        if (ring.size() >= ringCap) ring.erase(ring.begin());
        ring.push_back(json);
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

    void poll(const std::string& metaJson, const std::function<std::string(int)>& unitJson) {
        if (listenFd < 0) return;
        for (;;) {
            pollfd pfd{listenFd, POLLIN, 0};
            if (::poll(&pfd, 1, 0) <= 0 || !(pfd.revents & POLLIN)) break;
            const int cfd = ::accept4(listenFd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (cfd < 0) break;
            handle(cfd, metaJson, unitJson);
            ::close(cfd);
        }
    }

    void handle(int fd, const std::string& metaJson, const std::function<std::string(int)>& unitJson) {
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
        const std::size_t sp1 = line.find(' ');
        const std::size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : line.find(' ', sp1 + 1);
        if (sp1 == std::string::npos || sp2 == std::string::npos) {
            sendAll(fd, httpResponse(404, "text/plain", "bad request\n")); return;
        }
        const std::string method = line.substr(0, sp1);
        const std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);
        const std::size_t q = target.find('?');
        const std::string path = target.substr(0, q);
        const std::string query = (q == std::string::npos) ? "" : target.substr(q + 1);

        if (method == "GET" && path == "/") {
            sendAll(fd, httpResponse(200, "text/html; charset=utf-8", std::string(kWebuiPageHtml)));
            return;
        }
        if (method == "GET" && path == "/api/state") {
            std::uint64_t since = 0; bool haveSince = false;
            std::size_t p = query.find("since=");
            if (p != std::string::npos) { since = std::strtoull(query.c_str() + p + 6, nullptr, 10); haveSince = true; }
            std::string body = "[";
            bool first = true;
            for (const std::string& j : ring) {
                if (haveSince) {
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
            sendAll(fd, httpResponse(200, "application/json", metaJson));
            return;
        }
        if (method == "GET" && path == "/api/unit") {
            std::size_t p = query.find("id=");
            if (p == std::string::npos) { sendAll(fd, httpResponse(404, "text/plain", "missing id\n")); return; }
            const int id = static_cast<int>(std::strtol(query.c_str() + p + 3, nullptr, 10));
            sendAll(fd, httpResponse(200, "application/json", unitJson(id)));
            return;
        }
        if (method == "POST" && (path == "/api/pause" || path == "/api/resume")) {
            paused = (path == "/api/pause");
            sendAll(fd, httpResponse(200, "application/json", paused ? "{\"ok\":true,\"paused\":true}" : "{\"ok\":true,\"paused\":false}"));
            return;
        }
        sendAll(fd, httpResponse(404, "text/plain", "not found\n"));
    }
};


constexpr char kStateMagic[8] = {'V', 'M', 'I', 'N', 'D', '0', '0', '4'};
constexpr char kOldStateMagic1[8] = {'V', 'M', 'I', 'N', 'D', '0', '0', '1'};
constexpr char kOldStateMagic2[8] = {'V', 'M', 'I', 'N', 'D', '0', '0', '2'};
constexpr char kOldStateMagic3[8] = {'V', 'M', 'I', 'N', 'D', '0', '0', '3'};
constexpr std::uint32_t kStateVersion = 4;
constexpr std::uint32_t kStateEndian = 0x01020304u;
constexpr std::size_t kStateHeaderSize = 8 + 19 * 4 + 12 * 8 + 4;  // 200

const std::uint32_t* crcTable() {
    static std::uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        ready = true;
    }
    return table;
}

std::uint32_t crc32Update(std::uint32_t crc, const std::uint8_t* data, std::size_t len) {
    const std::uint32_t* table = crcTable();
    for (std::size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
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
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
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
        if (!ok || off + 4 > n) { ok = false; return 0; }
        const std::uint32_t v = static_cast<std::uint32_t>(p[off]) |
                                (static_cast<std::uint32_t>(p[off + 1]) << 8) |
                                (static_cast<std::uint32_t>(p[off + 2]) << 16) |
                                (static_cast<std::uint32_t>(p[off + 3]) << 24);
        off += 4;
        return v;
    }
    std::uint64_t u64() {
        if (!ok || off + 8 > n) { ok = false; return 0; }
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p[off + static_cast<std::size_t>(i)]) << (8 * i);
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

bool serializeSnapshot(const Config& cfg, std::uint64_t seed, std::uint64_t globalTick,
                       std::uint64_t tokenCount, const HostData& h,
                       std::vector<std::uint8_t>& out, std::string& err) {
    const std::size_t N = static_cast<std::size_t>(cfg.innerCount);
    const std::size_t E = static_cast<std::size_t>(cfg.entryCount);
    const std::size_t OC = static_cast<std::size_t>(cfg.outCount);
    const int D = cfg.dim;
    const std::size_t ED = static_cast<std::size_t>(cfg.innerCount) * static_cast<std::size_t>(cfg.innerOutDegree);
    const std::size_t EE = static_cast<std::size_t>(cfg.entryCount) * static_cast<std::size_t>(cfg.entryOutDegree);
    const std::size_t RE = static_cast<std::size_t>(cfg.entryCount) * static_cast<std::size_t>(cfg.reflectDegree);
    const std::size_t CE = static_cast<std::size_t>(cfg.outCount) * static_cast<std::size_t>(cfg.outFanout);
    if (h.innerTo.size() != ED || h.innerW.size() != ED || h.innerSim.size() != ED ||
        h.entryTo.size() != EE || h.entryW.size() != EE || h.entrySim.size() != EE ||
        h.outV.size() != OC * D || h.outBase.size() != OC * D ||
        h.outAct.size() != OC || h.outDecay.size() != OC || h.outRestore.size() != OC ||
        h.reflectTo.size() != RE || h.reflectW.size() != RE || h.reflectSim.size() != RE ||
        h.outConvTo.size() != CE || h.outConvW.size() != CE || h.outConvSim.size() != CE) {
    if (h.emotionDirs.size() != static_cast<std::size_t>(cfg.emotionDirs) * cfg.emotionZone) {
        err = "host emotion buffers do not match snapshot layout";
        return false;
    }
        err = "host state buffers do not match snapshot layout";
        return false;
    }
    const std::uint64_t entryEdgeCount = EE;
    const std::uint64_t innerEdgeCount = ED;
    const std::uint64_t reflectEdgeCount = RE;
    const std::uint64_t outConvEdgeCount = CE;
    const std::uint64_t unitBytes = static_cast<std::uint64_t>(2 * D + 3) * 4;
    const std::uint64_t entrySectionBytes = E * unitBytes;
    const std::uint64_t innerSectionBytes = N * unitBytes;
    const std::uint64_t outSectionBytes = OC * unitBytes;
    const std::uint64_t emotionBytes = 16 +
        static_cast<std::uint64_t>(cfg.emotionDirs) * cfg.emotionZone * 4;

    std::vector<std::uint8_t> payload;
    payload.reserve(static_cast<std::size_t>(entrySectionBytes + innerSectionBytes + outSectionBytes +
                                             (entryEdgeCount + innerEdgeCount + reflectEdgeCount + outConvEdgeCount) * 12 +
                                             emotionBytes));
    for (std::size_t i = 0; i < E; ++i) {
        for (int d = 0; d < D; ++d) bufF32(payload, h.entryV[i * D + d]);
        for (int d = 0; d < D; ++d) bufF32(payload, h.entryBase[i * D + d]);
        bufF32(payload, h.entryAct[i]);
        bufF32(payload, h.entryDecay[i]);
        bufF32(payload, h.entryRestore[i]);
    }
    for (std::size_t i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) bufF32(payload, h.innerV[i * D + d]);
        for (int d = 0; d < D; ++d) bufF32(payload, h.innerBase[i * D + d]);
        bufF32(payload, h.innerAct[i]);
        bufF32(payload, h.innerDecay[i]);
        bufF32(payload, h.innerRestore[i]);
    }
    for (std::size_t i = 0; i < OC; ++i) {
        for (int d = 0; d < D; ++d) bufF32(payload, h.outV[i * D + d]);
        for (int d = 0; d < D; ++d) bufF32(payload, h.outBase[i * D + d]);
        bufF32(payload, h.outAct[i]);
        bufF32(payload, h.outDecay[i]);
        bufF32(payload, h.outRestore[i]);
    }
    for (std::size_t e = 0; e < EE; ++e) {
        bufU32(payload, static_cast<std::uint32_t>(h.entryTo[e]));
        bufF32(payload, h.entryW[e]);
        bufF32(payload, h.entrySim[e]);
    }
    for (std::size_t e = 0; e < ED; ++e) {
        bufU32(payload, static_cast<std::uint32_t>(h.innerTo[e]));
        bufF32(payload, h.innerW[e]);
        bufF32(payload, h.innerSim[e]);
    }
    for (std::size_t e = 0; e < RE; ++e) {
        bufU32(payload, static_cast<std::uint32_t>(h.reflectTo[e]));
        bufF32(payload, h.reflectW[e]);
        bufF32(payload, h.reflectSim[e]);
    }
    for (std::size_t e = 0; e < CE; ++e) {
        bufU32(payload, static_cast<std::uint32_t>(h.outConvTo[e]));
        bufF32(payload, h.outConvW[e]);
        bufF32(payload, h.outConvSim[e]);
    }
    std::uint64_t emaBits = 0;
    std::memcpy(&emaBits, &h.eMa, sizeof(emaBits));
    bufU64(payload, emaBits);
    std::uint64_t needBits = 0;
    std::memcpy(&needBits, &h.need, sizeof(needBits));
    bufU64(payload, needBits);
    for (float f : h.emotionDirs) bufF32(payload, f);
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
    bufU64(header, seed);
    bufU64(header, globalTick);
    bufU64(header, tokenCount);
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

bool saveSnapshot(const std::string& path, const Config& cfg, std::uint64_t seed,
                  std::uint64_t globalTick, std::uint64_t tokenCount, const HostData& h,
                  std::string& err) {
    std::vector<std::uint8_t> blob;
    if (!serializeSnapshot(cfg, seed, globalTick, tokenCount, h, blob, err)) return false;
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
    const std::string dir = parentDir(path);
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
    return true;
}

enum class LoadStatus { Loaded, NotFound, Error };

LoadStatus loadSnapshot(const std::string& path, const Config& cfg, HostData& out,
                        std::uint64_t& seed, std::uint64_t& globalTick,
                        std::uint64_t& tokenCount, std::string& err) {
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
    if (std::memcmp(buf.data(), kOldStateMagic1, 8) == 0) return fail("old snapshot version 1 not supported");
    if (std::memcmp(buf.data(), kOldStateMagic2, 8) == 0) return fail("old snapshot version 2 not supported");
    if (std::memcmp(buf.data(), kOldStateMagic3, 8) == 0) return fail("old snapshot version 3 not supported");
    if (std::memcmp(buf.data(), kStateMagic, 8) != 0) return fail("bad magic (not a vector_mind snapshot)");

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
    const std::uint64_t fseed = r.u64();
    const std::uint64_t fglobalTick = r.u64();
    const std::uint64_t ftokenCount = r.u64();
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
    if (version != kStateVersion) return fail("unsupported version " + std::to_string(version));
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
    const std::uint64_t wantEntryEdges = static_cast<std::uint64_t>(cfg.entryCount) * cfg.entryOutDegree;
    const std::uint64_t wantInnerEdges = static_cast<std::uint64_t>(cfg.innerCount) * cfg.innerOutDegree;
    const std::uint64_t wantReflectEdges = static_cast<std::uint64_t>(cfg.entryCount) * cfg.reflectDegree;
    const std::uint64_t wantOutConvEdges = static_cast<std::uint64_t>(cfg.outCount) * cfg.outFanout;
    const std::uint64_t wantEmotionBytes = 16 +
        static_cast<std::uint64_t>(cfg.emotionDirs) * cfg.emotionZone * 4;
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
        if (payloadBytes > static_cast<std::uint64_t>(bodyBytes)) return fail("truncated: payload shorter than declared");
        return fail("size mismatch: unexpected trailing bytes");
    }
    std::uint32_t crc = 0xFFFFFFFFu;
    crc = crc32Update(crc, buf.data(), kStateHeaderSize - 4);
    const std::uint8_t zero4[4] = {0, 0, 0, 0};
    crc = crc32Update(crc, zero4, 4);
    if (payloadBytes > 0) crc = crc32Update(crc, buf.data() + kStateHeaderSize, static_cast<std::size_t>(payloadBytes));
    crc = crc32Finish(crc);
    if (crc != storedCrc) return fail("CRC32 mismatch (snapshot corrupted)");

    ByteReader pr{buf.data() + kStateHeaderSize, static_cast<std::size_t>(payloadBytes)};
    HostData h;
    const std::size_t E = cfg.entryCount;
    const std::size_t N = cfg.innerCount;
    const std::size_t OC = cfg.outCount;
    const std::size_t D = cfg.dim;
    auto readUnits = [&](std::size_t count, std::vector<float>& V, std::vector<float>& Base,
                         std::vector<float>& Act, std::vector<float>& Decay,
                         std::vector<float>& Restore, const char* what) -> bool {
        V.resize(count * D); Base.resize(count * D); Act.resize(count); Decay.resize(count); Restore.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t d = 0; d < D; ++d) V[i * D + d] = pr.f32();
            for (std::size_t d = 0; d < D; ++d) Base[i * D + d] = pr.f32();
            Act[i] = pr.f32(); Decay[i] = pr.f32(); Restore[i] = pr.f32();
            if (!pr.ok) { err = std::string("state file '") + path + "': truncated unit data (" + what + ")"; return false; }
            if (!std::isfinite(Act[i]) || Act[i] < 0.0f ||
                !std::isfinite(Decay[i]) || Decay[i] <= 0.0f || Decay[i] > 1.0f ||
                !std::isfinite(Restore[i]) || Restore[i] <= 0.0f || Restore[i] > 1.0f) {
                err = std::string("state file '") + path + "': invalid unit scalar (" + what + ")";
                return false;
            }
            for (std::size_t d = 0; d < D; ++d) {
                if (!std::isfinite(V[i * D + d]) || !std::isfinite(Base[i * D + d])) {
                    err = std::string("state file '") + path + "': non-finite vector component (" + what + ")";
                    return false;
                }
            }
        }
        return true;
    };
    if (!readUnits(E, h.entryV, h.entryBase, h.entryAct, h.entryDecay, h.entryRestore, "entry")) return LoadStatus::Error;
    if (!readUnits(N, h.innerV, h.innerBase, h.innerAct, h.innerDecay, h.innerRestore, "inner")) return LoadStatus::Error;
    if (!readUnits(OC, h.outV, h.outBase, h.outAct, h.outDecay, h.outRestore, "out")) return LoadStatus::Error;
    auto readEdges = [&](std::size_t count, std::vector<int>& To, std::vector<float>& W,
                         std::vector<float>& Sim, std::uint32_t targetLimit, const char* what) -> bool {
        To.resize(count); W.resize(count); Sim.resize(count);
        for (std::size_t e = 0; e < count; ++e) {
            const std::uint32_t to = pr.u32();
            const float w = pr.f32();
            const float sim = pr.f32();
            if (!pr.ok) { err = std::string("state file '") + path + "': truncated edge data (" + what + ")"; return false; }
            if (to >= targetLimit) { err = std::string("state file '") + path + "': edge target out of range (" + what + ")"; return false; }
            if (!std::isfinite(w) || w < 0.0f || w > 1.0f || !std::isfinite(sim) || sim < 0.0f || sim > 1.0f) {
                err = std::string("state file '") + path + "': edge w/sim out of range (" + what + ")";
                return false;
            }
            To[e] = static_cast<int>(to); W[e] = w; Sim[e] = sim;
        }
        return true;
    };
    if (!readEdges(wantEntryEdges, h.entryTo, h.entryW, h.entrySim, cfg.innerCount, "entry")) return LoadStatus::Error;
    if (!readEdges(wantInnerEdges, h.innerTo, h.innerW, h.innerSim, cfg.innerCount, "inner")) return LoadStatus::Error;
    if (!readEdges(wantReflectEdges, h.reflectTo, h.reflectW, h.reflectSim, cfg.outCount, "reflex")) return LoadStatus::Error;
    if (!readEdges(wantOutConvEdges, h.outConvTo, h.outConvW, h.outConvSim, cfg.innerCount, "convergence")) return LoadStatus::Error;
    const std::uint64_t emaBits = pr.u64();
    double fema = 0.0;
    std::memcpy(&fema, &emaBits, sizeof(fema));
    if (!pr.ok || !std::isfinite(fema) || fema < 0.0) return fail("invalid e_ma");
    const std::uint64_t needBits = pr.u64();
    double fneed = 0.0;
    std::memcpy(&fneed, &needBits, sizeof(fneed));
    if (!pr.ok || !std::isfinite(fneed) || fneed < 0.0 || fneed > 1.0) return fail("invalid need");
    h.emotionDirs.resize(static_cast<std::size_t>(cfg.emotionDirs) * cfg.emotionZone);
    for (float& f : h.emotionDirs) {
        f = pr.f32();
        if (!pr.ok || !std::isfinite(f)) return fail("invalid emotion direction data");
    }
    if (!pr.ok || pr.off != pr.n) return fail("payload has unread or missing bytes");

    out = std::move(h);
    out.eMa = fema;
    out.need = fneed;
    seed = fseed;
    globalTick = fglobalTick;
    tokenCount = ftokenCount;
    return LoadStatus::Loaded;
}

// ------------------------------ kernels --------------------------------
__global__ void k_accumulate(int N, const int* inStart, const int* inFrom, const int* inEdgeIdx,
                             const float* outW, const float* outSim, const float* act,
                             const int* eInStart, const int* eInFrom, const int* eInEdgeIdx,
                             const float* entryW, const float* entrySim, const float* entryAct,
                             float* inp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float sum = 0.0f;
    for (int e = inStart[i]; e < inStart[i + 1]; ++e) {
        const int ei = inEdgeIdx[e];
        sum += (outW[ei] * outSim[ei]) * act[inFrom[e]];
    }
    for (int e = eInStart[i]; e < eInStart[i + 1]; ++e) {
        const int ei = eInEdgeIdx[e];
        sum += (entryW[ei] * entrySim[ei]) * entryAct[eInFrom[e]];
    }
    inp[i] = sum;
}

__global__ void k_activate(int N, int groupSize, const float* decay, const float* act,
                           const float* inp, float* score, float* oldAct) {
    const int g = blockIdx.x;
    const int base = g * groupSize;
    __shared__ float smax[256];
    float localMax = -3.402823466e+38f;
    for (int j = threadIdx.x; j < groupSize; j += blockDim.x) {
        const int i = base + j;
        const float c = decay[i] * act[i] + kGain * inp[i];
        if (c > localMax) localMax = c;
    }
    smax[threadIdx.x] = localMax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (smax[threadIdx.x + s] > smax[threadIdx.x]) smax[threadIdx.x] = smax[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float gmax = smax[0];
    for (int j = threadIdx.x; j < groupSize; j += blockDim.x) {
        const int i = base + j;
        const float c = decay[i] * act[i] + kGain * inp[i];
        float a = c - kThreshold - kLateral * gmax;
        if (a < 0.0f) a = 0.0f;
        a = a / (kSoftSat + a);
        score[i] = a;
        oldAct[i] = act[i];
    }
}

__global__ void k_applyTopK(int K, const float* sortedScore, const int* sortedIdx,
                            std::uint64_t tick, float* nextAct) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const int idx = sortedIdx[k];
    const float a = sortedScore[k];
    nextAct[idx] = (a > 0.0f) ? fmaxf(0.0f, a + d_tieJitter(idx, tick)) : 0.0f;
}

__global__ void k_restoreInner(int N, int dim, const float* restore, float* v, const float* base,
                               const float* actNew, const float* oldAct, float eps,
                               std::uint8_t* dirty) {
    const int unitsPerBlock = blockDim.x / 32;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int i = blockIdx.x * unitsPerBlock + warp;
    if (i >= N) return;
    const float r = restore[i];
    float vDelta = 0.0f;
    double sumsq = 0.0;
    for (int d = lane; d < dim; d += 32) {
        const std::size_t off = static_cast<std::size_t>(i) * dim + d;
        const float oldV = v[off];
        const float newV = r * oldV + (1.0f - r) * base[off];
        v[off] = newV;
        const float dv = fabsf(newV - oldV);
        if (dv > vDelta) vDelta = dv;
        sumsq += static_cast<double>(newV) * static_cast<double>(newV);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
    }
    sumsq = __shfl_sync(0xffffffffu, sumsq, 0);
    if (sumsq < 1e-12) {
        for (int d = lane; d < dim; d += 32) v[static_cast<std::size_t>(i) * dim + d] = base[static_cast<std::size_t>(i) * dim + d];
    } else {
        const float inv = static_cast<float>(1.0 / sqrt(sumsq));
        for (int d = lane; d < dim; d += 32) v[static_cast<std::size_t>(i) * dim + d] *= inv;
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, vDelta, off);
        if (o > vDelta) vDelta = o;
    }
    vDelta = __shfl_sync(0xffffffffu, vDelta, 0);
    if (lane == 0) {
        const float aDelta = fabsf(actNew[i] - oldAct[i]);
        dirty[i] = (aDelta > eps || vDelta > eps) ? 1 : 0;
    }
}

__global__ void k_refreshFull(int edgeCount, int deg, const int* outTo, const float* v,
                              float* outSim, int dim) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / deg;
    const int dst = outTo[e];
    outSim[e] = d_cosSim(&v[static_cast<std::size_t>(src) * dim],
                         &v[static_cast<std::size_t>(dst) * dim], dim);
}

__global__ void k_refreshDirtyInner(int edgeCount, int deg, const int* outTo, const float* v,
                                    float* outSim, int dim, const std::uint8_t* dirty) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / deg;
    const int dst = outTo[e];
    if (dirty[src] || dirty[dst]) {
        outSim[e] = d_cosSim(&v[static_cast<std::size_t>(src) * dim],
                             &v[static_cast<std::size_t>(dst) * dim], dim);
    }
}

__global__ void k_refreshFullEntry(int edgeCount, int edeg, const int* entryTo, const float* entryV,
                                   const float* innerV, float* entrySim, int dim) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / edeg;
    const int dst = entryTo[e];
    entrySim[e] = d_cosSim(&entryV[static_cast<std::size_t>(src) * dim],
                           &innerV[static_cast<std::size_t>(dst) * dim], dim);
}

__global__ void k_refreshDirtyEntry(int edgeCount, int edeg, const int* entryTo, const float* entryV,
                                    const float* innerV, float* entrySim, int dim,
                                    const std::uint8_t* dirtyInner, const std::uint8_t* dirtyEntry) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / edeg;
    const int dst = entryTo[e];
    if (dirtyEntry[src] || dirtyInner[dst]) {
        entrySim[e] = d_cosSim(&entryV[static_cast<std::size_t>(src) * dim],
                               &innerV[static_cast<std::size_t>(dst) * dim], dim);
    }
}

__global__ void k_plasticInner(int edgeCount, int deg, const int* outTo, const float* act,
                               float* outW) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / deg;
    const int dst = outTo[e];
    const float common = act[src] * act[dst];
    float w = outW[e] + kLrPlusInner * common * (1.0f - outW[e]) - kLrMinus * outW[e] * (1.0f - common);
    if (w < 0.0f) w = 0.0f;
    if (w > 1.0f) w = 1.0f;
    outW[e] = w;
}

__global__ void k_plasticEntry(int edgeCount, int edeg, const int* entryTo, const float* entryAct,
                               const float* act, float* entryW) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / edeg;
    const int dst = entryTo[e];
    const float common = entryAct[src] * act[dst];
    float w = entryW[e] + kLrPlusEntry * common * (1.0f - entryW[e]) - kLrMinus * entryW[e] * (1.0f - common);
    if (w < 0.0f) w = 0.0f;
    if (w > 1.0f) w = 1.0f;
    entryW[e] = w;
}

__global__ void k_entryDecay(int E, float* entryAct, const float* entryDecay) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    float a = entryAct[i] * entryDecay[i];
    if (a < 1e-7f) a = 0.0f;
    entryAct[i] = a;
}

__global__ void k_fatigueEma(int E, const float* entryAct, double* eMa, float beta) {
    __shared__ double ssum[256];
    const int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < E; i += blockDim.x) sum += static_cast<double>(entryAct[i]);
    ssum[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const double mean = ssum[0] / static_cast<double>(E);
        *eMa = (1.0 - static_cast<double>(beta)) * (*eMa) + static_cast<double>(beta) * mean;
    }
}

__global__ void k_needUpdate(int E, const float* entryAct, double* need, float rise, float decay, float gain, float xref) {
    if (gain <= 0.0f) return;
    __shared__ double ssum[256];
    const int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < E; i += blockDim.x) sum += static_cast<double>(entryAct[i]);
    ssum[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const double xT = ssum[0] / static_cast<double>(E);
        double d = *need;
        if (xT <= 1e-6) {
            d += static_cast<double>(rise) * (1.0 - d);
        } else {
            const double strength = fmin(1.0, xT / static_cast<double>(xref));
            d *= (1.0 - static_cast<double>(decay) * strength);
        }
        if (d < 0.0) d = 0.0;
        if (d > 1.0) d = 1.0;
        *need = d;
    }
}

// Word vector table (runtime input only; not stored in snapshot).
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

// Single-thread injection: mirrors CPU injectToken RNG sequence exactly.
__global__ void k_inject(int E, int dim, int entryCount, std::uint64_t routeKey,
                         float* entryAct, float* entryV, const float* entryBase, float needScale) {
    std::uint64_t state = routeKey;
    const float amounts[3] = {0.95f, 0.60f, 0.30f};
    int idx[3];
    for (int r = 0; r < 3; ++r) {
        int c = d_rngBelow(state, entryCount);
        bool dup = true;
        while (dup) {
            dup = false;
            for (int k = 0; k < r; ++k) if (idx[k] == c) { dup = true; break; }
            if (dup) c = (c + 1) % entryCount;
        }
        idx[r] = c;
    }
    for (int r = 0; r < 3; ++r) {
        const int i = idx[r];
        float a = entryAct[i] + amounts[r] * needScale;
        if (a > kEntryMaxAct) a = kEntryMaxAct;
        entryAct[i] = a;
        double sumsq = 0.0;
        for (int d = 0; d < dim; ++d) {
            const float pert = d_rngUniform(state, -0.10f, 0.10f);
            const float nv = entryV[static_cast<std::size_t>(i) * dim + d] + pert;
            entryV[static_cast<std::size_t>(i) * dim + d] = nv;
            sumsq += static_cast<double>(nv) * static_cast<double>(nv);
        }
        if (sumsq < 1e-12) {
            for (int d = 0; d < dim; ++d) entryV[static_cast<std::size_t>(i) * dim + d] = entryBase[static_cast<std::size_t>(i) * dim + d];
        } else {
            const float inv = static_cast<float>(1.0 / sqrt(sumsq));
            for (int d = 0; d < dim; ++d) entryV[static_cast<std::size_t>(i) * dim + d] *= inv;
        }
    }
}

// ------------------------------ out kernels ------------------------------
__global__ void k_outInput(int OC, int fanout, float rscale,
                           const int* rInStart, const int* rInFrom, const int* rInEdgeIdx,
                           const float* reflectW, const float* reflectSim, const float* entryAct,
                           const int* outConvTo, const float* outConvW, const float* outConvSim,
                           const float* innerAct, float* outInp) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= OC) return;
    float sum = 0.0f;
    if (rscale != 0.0f) {
        for (int e = rInStart[o]; e < rInStart[o + 1]; ++e) {
            const int ei = rInEdgeIdx[e];
            sum += (reflectW[ei] * rscale * reflectSim[ei]) * entryAct[rInFrom[e]];
        }
    }
    const std::size_t base = static_cast<std::size_t>(o) * fanout;
    for (int k = 0; k < fanout; ++k) {
        const float w = outConvW[base + k];
        const float sim = outConvSim[base + k];
        sum += (w * sim) * innerAct[outConvTo[base + k]];
    }
    outInp[o] = sum;
}

__global__ void k_outActivate(int OC, int groupSize, const float* decay, const float* act,
                              const float* inp, float* score, float* oldAct, float fold) {
    const int g = blockIdx.x;
    const int base = g * groupSize;
    __shared__ float smax[256];
    float localMax = -3.402823466e+38f;
    for (int j = threadIdx.x; j < groupSize; j += blockDim.x) {
        const int i = base + j;
        const float c = decay[i] * act[i] + kGain * inp[i];
        if (c > localMax) localMax = c;
    }
    smax[threadIdx.x] = localMax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && smax[threadIdx.x + s] > smax[threadIdx.x]) smax[threadIdx.x] = smax[threadIdx.x + s];
        __syncthreads();
    }
    const float gmax = smax[0];
    for (int j = threadIdx.x; j < groupSize; j += blockDim.x) {
        const int i = base + j;
        const float c = decay[i] * act[i] + kGain * inp[i];
        float a = c - kThreshold - kLateral * gmax;
        a = a / fold - kThreshold;
        if (a < 0.0f) a = 0.0f;
        score[i] = a / (kSoftSat * fold + a);
        oldAct[i] = act[i];
    }
}

__global__ void k_applyOutTopK(int K, const float* sortedScore, const int* sortedIdx,
                               std::uint64_t tick, float* nextAct) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const int idx = sortedIdx[k];
    const float a = sortedScore[k];
    nextAct[idx] = (a > 0.0f) ? fmaxf(0.0f, a + d_tieJitter(idx, tick)) : 0.0f;
}

__global__ void k_restoreOut(int OC, int dim, const float* restore, float* v, const float* base,
                             const float* actNew, const float* oldAct, float eps, std::uint8_t* dirty) {
    const int unitsPerBlock = blockDim.x / 32;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int i = blockIdx.x * unitsPerBlock + warp;
    if (i >= OC) return;
    const float r = restore[i];
    float vDelta = 0.0f;
    double sumsq = 0.0;
    for (int d = lane; d < dim; d += 32) {
        const std::size_t off = static_cast<std::size_t>(i) * dim + d;
        const float oldV = v[off];
        const float newV = r * oldV + (1.0f - r) * base[off];
        v[off] = newV;
        const float dv = fabsf(newV - oldV);
        if (dv > vDelta) vDelta = dv;
        sumsq += static_cast<double>(newV) * static_cast<double>(newV);
    }
    for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
    sumsq = __shfl_sync(0xffffffffu, sumsq, 0);
    if (sumsq < 1e-12) {
        for (int d = lane; d < dim; d += 32) v[static_cast<std::size_t>(i) * dim + d] = base[static_cast<std::size_t>(i) * dim + d];
    } else {
        const float inv = static_cast<float>(1.0 / sqrt(sumsq));
        for (int d = lane; d < dim; d += 32) v[static_cast<std::size_t>(i) * dim + d] *= inv;
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, vDelta, off);
        if (o > vDelta) vDelta = o;
    }
    vDelta = __shfl_sync(0xffffffffu, vDelta, 0);
    if (lane == 0) {
        const float aDelta = fabsf(actNew[i] - oldAct[i]);
        dirty[i] = (aDelta > eps || vDelta > eps) ? 1 : 0;
    }
}

__global__ void k_refreshFullReflect(int edgeCount, int deg, const int* reflectTo,
                                     const float* entryV, const float* outV, float* reflectSim, int dim) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / deg;
    const int dst = reflectTo[e];
    reflectSim[e] = d_cosSim(&entryV[static_cast<std::size_t>(src) * dim],
                             &outV[static_cast<std::size_t>(dst) * dim], dim);
}

__global__ void k_refreshDirtyReflect(int edgeCount, int deg, const int* reflectTo,
                                      const float* entryV, const float* outV, float* reflectSim, int dim,
                                      const std::uint8_t* dirtyEntry, const std::uint8_t* dirtyOut) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / deg;
    const int dst = reflectTo[e];
    if (dirtyEntry[src] || dirtyOut[dst]) {
        reflectSim[e] = d_cosSim(&entryV[static_cast<std::size_t>(src) * dim],
                                 &outV[static_cast<std::size_t>(dst) * dim], dim);
    }
}

__global__ void k_refreshFullConv(int edgeCount, int fanout, const int* outConvTo,
                                  const float* innerV, const float* outV, float* outConvSim, int dim) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / fanout;
    const int dst = outConvTo[e];
    outConvSim[e] = d_cosSim(&innerV[static_cast<std::size_t>(dst) * dim],
                             &outV[static_cast<std::size_t>(src) * dim], dim);
}

__global__ void k_refreshDirtyConv(int edgeCount, int fanout, const int* outConvTo,
                                   const float* innerV, const float* outV, float* outConvSim, int dim,
                                   const std::uint8_t* dirtyInner, const std::uint8_t* dirtyOut) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / fanout;
    const int dst = outConvTo[e];
    if (dirtyOut[src] || dirtyInner[dst]) {
        outConvSim[e] = d_cosSim(&innerV[static_cast<std::size_t>(dst) * dim],
                                 &outV[static_cast<std::size_t>(src) * dim], dim);
    }
}

__global__ void k_plasticReflect(int edgeCount, int deg, const int* reflectTo,
                                 const float* entryAct, const float* outAct, float* reflectW) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / deg;
    const float common = entryAct[src] * outAct[reflectTo[e]];
    float w = reflectW[e] + kLrPlusEntry * common * (1.0f - reflectW[e]) - kLrMinus * reflectW[e] * (1.0f - common);
    if (w < 0.0f) w = 0.0f;
    if (w > 1.0f) w = 1.0f;
    reflectW[e] = w;
}

__global__ void k_plasticConv(int edgeCount, int fanout, const int* outConvTo,
                              const float* outAct, const float* innerAct, float* outConvW) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;
    const int src = e / fanout;
    const float common = outAct[src] * innerAct[outConvTo[e]];
    float w = outConvW[e] + kLrPlusInner * common * (1.0f - outConvW[e]) - kLrMinus * outConvW[e] * (1.0f - common);
    if (w < 0.0f) w = 0.0f;
    if (w > 1.0f) w = 1.0f;
    outConvW[e] = w;
}

struct Dev {
    Config cfg;
    int N = 0, E = 0, OC = 0, dim = 0, deg = 0, edeg = 0, R = 0, F = 0, entryCount = 0;
    std::uint64_t globalTick = 0;
    std::uint64_t tokenCount = 0;
    float *entryV, *entryBase, *entryAct, *entryDecay, *entryRestore;
    float *innerV, *innerBase, *innerAct, *innerDecay, *innerRestore;
    float *outV, *outBase, *outAct, *outDecay, *outRestore;
    int *innerTo, *entryTo, *reflectTo, *outConvTo;
    float *innerW, *innerSim, *entryW, *entrySim, *reflectW, *reflectSim, *outConvW, *outConvSim;
    int *inStart, *inFrom, *inEdgeIdx;
    int *eInStart, *eInFrom, *eInEdgeIdx;
    int *rInStart, *rInFrom, *rInEdgeIdx;
    int *cInStart, *cInFrom, *cInEdgeIdx;
    float *inp, *score, *oldAct, *nextAct, *oldEntryAct;
    float *outInp, *outScore, *outOldAct, *outNextAct;
    double *eMaDevice;
    double *needDevice;
    std::vector<float> hEmotionDirs;
    const WordVectors* wordVectors = nullptr;
    std::vector<float> hEntryBase;
    std::uint64_t seedForMeta = 0;
    int webuiEvery = 1;
    bool webuiPaused = false;
    double cachedNeed = 0.0;
    double cachedEma = 0.0;
    std::uint8_t *dirtyInner, *dirtyEntry, *dirtyOut;
    int *idxSrc, *sortedIdx, *sortIdxTmp;
    float *scoreIn, *sortedScore, *sortScoreTmp;
    int *outIdxSrc, *outSortedIdx;
    float *outScoreIn, *outSortedScore;
    void *sortTemp = nullptr; size_t sortTempBytes = 0;

    void allocAll() {
        N = cfg.innerCount; E = cfg.entryCount; OC = cfg.outCount; dim = cfg.dim;
        deg = cfg.innerOutDegree; edeg = cfg.entryOutDegree;
        R = cfg.reflectDegree; F = cfg.outFanout; entryCount = cfg.entryCount;
        const std::size_t ED = static_cast<std::size_t>(N) * deg;
        const std::size_t EE = static_cast<std::size_t>(E) * edeg;
        const std::size_t RE = static_cast<std::size_t>(E) * R;
        const std::size_t CE = static_cast<std::size_t>(OC) * F;
        auto alloc = [](auto** p, std::size_t n) { CUDA_CHECK(cudaMalloc(p, n * sizeof(**p))); };
        alloc(&entryV, static_cast<std::size_t>(E) * dim);
        alloc(&entryBase, static_cast<std::size_t>(E) * dim);
        alloc(&entryAct, static_cast<std::size_t>(E));
        alloc(&entryDecay, static_cast<std::size_t>(E));
        alloc(&entryRestore, static_cast<std::size_t>(E));
        alloc(&innerV, static_cast<std::size_t>(N) * dim);
        alloc(&innerBase, static_cast<std::size_t>(N) * dim);
        alloc(&innerAct, static_cast<std::size_t>(N));
        alloc(&innerDecay, static_cast<std::size_t>(N));
        alloc(&innerRestore, static_cast<std::size_t>(N));
        alloc(&outV, static_cast<std::size_t>(OC) * dim);
        alloc(&outBase, static_cast<std::size_t>(OC) * dim);
        alloc(&outAct, static_cast<std::size_t>(OC));
        alloc(&outDecay, static_cast<std::size_t>(OC));
        alloc(&outRestore, static_cast<std::size_t>(OC));
        alloc(&innerTo, ED); alloc(&innerW, ED); alloc(&innerSim, ED);
        alloc(&entryTo, EE); alloc(&entryW, EE); alloc(&entrySim, EE);
        alloc(&reflectTo, RE); alloc(&reflectW, RE); alloc(&reflectSim, RE);
        alloc(&outConvTo, CE); alloc(&outConvW, CE); alloc(&outConvSim, CE);
        alloc(&inStart, static_cast<std::size_t>(N) + 1);
        alloc(&inFrom, ED); alloc(&inEdgeIdx, ED);
        alloc(&eInStart, static_cast<std::size_t>(N) + 1);
        alloc(&eInFrom, EE); alloc(&eInEdgeIdx, EE);
        alloc(&rInStart, static_cast<std::size_t>(OC) + 1);
        alloc(&rInFrom, RE); alloc(&rInEdgeIdx, RE);
        alloc(&cInStart, static_cast<std::size_t>(N) + 1);
        alloc(&cInFrom, CE); alloc(&cInEdgeIdx, CE);
        alloc(&inp, static_cast<std::size_t>(N));
        alloc(&score, static_cast<std::size_t>(N));
        alloc(&oldAct, static_cast<std::size_t>(N));
        alloc(&nextAct, static_cast<std::size_t>(N));
        alloc(&oldEntryAct, static_cast<std::size_t>(E));
        alloc(&outInp, static_cast<std::size_t>(OC));
        alloc(&outScore, static_cast<std::size_t>(OC));
        alloc(&outOldAct, static_cast<std::size_t>(OC));
        alloc(&outNextAct, static_cast<std::size_t>(OC));
        alloc(&eMaDevice, 1);
        alloc(&needDevice, 1);
        alloc(&dirtyInner, static_cast<std::size_t>(N));
        alloc(&dirtyEntry, static_cast<std::size_t>(E));
        alloc(&dirtyOut, static_cast<std::size_t>(OC));
        alloc(&idxSrc, static_cast<std::size_t>(N));
        alloc(&sortedIdx, static_cast<std::size_t>(N));
        alloc(&sortIdxTmp, static_cast<std::size_t>(N));
        alloc(&scoreIn, static_cast<std::size_t>(N));
        alloc(&sortedScore, static_cast<std::size_t>(N));
        alloc(&sortScoreTmp, static_cast<std::size_t>(N));
        alloc(&outIdxSrc, static_cast<std::size_t>(OC));
        alloc(&outSortedIdx, static_cast<std::size_t>(OC));
        alloc(&outScoreIn, static_cast<std::size_t>(OC));
        alloc(&outSortedScore, static_cast<std::size_t>(OC));
        size_t bytes = 0;
        cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes, scoreIn, sortedScore,
                                                  idxSrc, sortedIdx, N);
        size_t obytes = 0;
        cub::DeviceRadixSort::SortPairsDescending(nullptr, obytes, outScoreIn, outSortedScore,
                                                  outIdxSrc, outSortedIdx, OC);
        bytes = std::max(bytes, obytes);
        sortTempBytes = bytes;
        CUDA_CHECK(cudaMalloc(&sortTemp, sortTempBytes));
    }

    void uploadHost(const HostData& h) {
        auto up = [&](auto* dst, const auto& src) {
            CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(src[0]), cudaMemcpyHostToDevice));
        };
        up(entryV, h.entryV); up(entryBase, h.entryBase); up(entryAct, h.entryAct);
        up(entryDecay, h.entryDecay); up(entryRestore, h.entryRestore);
        up(innerV, h.innerV); up(innerBase, h.innerBase); up(innerAct, h.innerAct);
        up(innerDecay, h.innerDecay); up(innerRestore, h.innerRestore);
        up(outV, h.outV); up(outBase, h.outBase); up(outAct, h.outAct);
        up(outDecay, h.outDecay); up(outRestore, h.outRestore);
        up(innerTo, h.innerTo); up(innerW, h.innerW); up(entryTo, h.entryTo); up(entryW, h.entryW);
        up(reflectTo, h.reflectTo); up(reflectW, h.reflectW); up(reflectSim, h.reflectSim);
        up(outConvTo, h.outConvTo); up(outConvW, h.outConvW); up(outConvSim, h.outConvSim);
        up(inStart, h.inStart); up(inFrom, h.inFrom); up(inEdgeIdx, h.inEdgeIdx);
        up(eInStart, h.eInStart); up(eInFrom, h.eInFrom); up(eInEdgeIdx, h.eInEdgeIdx);
        up(rInStart, h.rInStart); up(rInFrom, h.rInFrom); up(rInEdgeIdx, h.rInEdgeIdx);
        up(cInStart, h.cInStart); up(cInFrom, h.cInFrom); up(cInEdgeIdx, h.cInEdgeIdx);
        const bool haveSims = h.innerSim.size() == h.innerW.size() && h.entrySim.size() == h.entryW.size();
        up(oldEntryAct, h.entryAct);
        std::vector<int> srcIdx(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) srcIdx[static_cast<std::size_t>(i)] = i;
        up(idxSrc, srcIdx);
        std::vector<int> outIdxInit(static_cast<std::size_t>(OC));
        for (int i = 0; i < OC; ++i) outIdxInit[static_cast<std::size_t>(i)] = i;
        up(outIdxSrc, outIdxInit);
        CUDA_CHECK(cudaMemcpy(eMaDevice, &h.eMa, sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(needDevice, &h.need, sizeof(double), cudaMemcpyHostToDevice));
        hEmotionDirs = h.emotionDirs;
        hEntryBase = h.entryBase;
        const int ED = N * deg, EE = E * edeg;
        if (haveSims) {
            up(innerSim, h.innerSim); up(entrySim, h.entrySim);
        } else {
            if (ED > 0) k_refreshFull<<<(ED + 255) / 256, 256>>>(ED, deg, innerTo, innerV, innerSim, dim);
            if (EE > 0) k_refreshFullEntry<<<(EE + 255) / 256, 256>>>(EE, edeg, entryTo, entryV, innerV, entrySim, dim);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

// Copy mutable device state back to host buffers (for snapshot save).
void downloadDeviceState(const Dev& d, HostData& h) {
    const std::size_t N = static_cast<std::size_t>(d.N);
    const std::size_t E = static_cast<std::size_t>(d.E);
    const std::size_t D = static_cast<std::size_t>(d.dim);
    const std::size_t ED = N * static_cast<std::size_t>(d.deg);
    const std::size_t EE = E * static_cast<std::size_t>(d.edeg);
    auto down = [&](std::vector<float>& dst, const float* devPtr) {
        CUDA_CHECK(cudaMemcpy(dst.data(), devPtr, dst.size() * sizeof(dst[0]), cudaMemcpyDeviceToHost));
    };
    h.entryV.resize(E * D); h.entryBase.resize(E * D); h.entryAct.resize(E);
    h.entryDecay.resize(E); h.entryRestore.resize(E);
    h.innerV.resize(N * D); h.innerBase.resize(N * D); h.innerAct.resize(N);
    h.innerDecay.resize(N); h.innerRestore.resize(N);
    h.innerW.resize(ED); h.innerSim.resize(ED);
    h.entryW.resize(EE); h.entrySim.resize(EE);
    const std::size_t RE = static_cast<std::size_t>(d.E) * d.R;
    const std::size_t CE = static_cast<std::size_t>(d.OC) * d.F;
    h.outV.resize(static_cast<std::size_t>(d.OC) * D);
    h.outBase.resize(static_cast<std::size_t>(d.OC) * D);
    h.outAct.resize(static_cast<std::size_t>(d.OC));
    h.outDecay.resize(static_cast<std::size_t>(d.OC));
    h.outRestore.resize(static_cast<std::size_t>(d.OC));
    h.reflectW.resize(RE); h.reflectSim.resize(RE); h.reflectTo.resize(RE);
    h.outConvW.resize(CE); h.outConvSim.resize(CE); h.outConvTo.resize(CE);
    h.emotionDirs = d.hEmotionDirs;
    h.innerTo.resize(ED); h.entryTo.resize(EE);
    down(h.entryV, d.entryV); down(h.entryBase, d.entryBase); down(h.entryAct, d.entryAct);
    down(h.entryDecay, d.entryDecay); down(h.entryRestore, d.entryRestore);
    down(h.innerV, d.innerV); down(h.innerBase, d.innerBase); down(h.innerAct, d.innerAct);
    down(h.innerDecay, d.innerDecay); down(h.innerRestore, d.innerRestore);
    down(h.innerW, d.innerW); down(h.innerSim, d.innerSim);
    down(h.entryW, d.entryW); down(h.entrySim, d.entrySim);
    down(h.outV, d.outV); down(h.outBase, d.outBase); down(h.outAct, d.outAct);
    down(h.outDecay, d.outDecay); down(h.outRestore, d.outRestore);
    down(h.reflectW, d.reflectW); down(h.reflectSim, d.reflectSim);
    down(h.outConvW, d.outConvW); down(h.outConvSim, d.outConvSim);
    auto downInt = [&](std::vector<int>& dst, const int* devPtr) {
        CUDA_CHECK(cudaMemcpy(dst.data(), devPtr, dst.size() * sizeof(int), cudaMemcpyDeviceToHost));
    };
    downInt(h.innerTo, d.innerTo);
    downInt(h.entryTo, d.entryTo);
    downInt(h.reflectTo, d.reflectTo);
    downInt(h.outConvTo, d.outConvTo);
    CUDA_CHECK(cudaMemcpy(&h.eMa, d.eMaDevice, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h.need, d.needDevice, sizeof(double), cudaMemcpyDeviceToHost));
}
int ceilDiv(int a, int b) { return (a + b - 1) / b; }

__global__ void k_applyWordVec(int dim, int n, const int* idxs, const float* amps, const float* wv,
                              float* entryAct, float* entryV) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const int i = idxs[r];
    const float amp = amps[r];
    if (amp > 0.0f) {
        float a = entryAct[i] + amp;
        if (a > kEntryMaxAct) a = kEntryMaxAct;
        entryAct[i] = a;
    }
    double sumsq = 0.0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float nv = 0.85f * entryV[static_cast<std::size_t>(i) * dim + d] + 0.15f * wv[d];
        entryV[static_cast<std::size_t>(i) * dim + d] = nv;
        sumsq += static_cast<double>(nv) * static_cast<double>(nv);
    }
    __shared__ double ssum[256];
    ssum[threadIdx.x] = sumsq;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) ssum[threadIdx.x] += ssum[threadIdx.x + st];
        __syncthreads();
    }
    const double total = ssum[0];
    if (total < 1e-12) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) entryV[static_cast<std::size_t>(i) * dim + d] = wv[d];
    } else {
        const float inv = static_cast<float>(1.0 / sqrt(total));
        for (int d = threadIdx.x; d < dim; d += blockDim.x) entryV[static_cast<std::size_t>(i) * dim + d] *= inv;
    }
}

void injectTokenDev(Dev& d, const std::string& token) {
    double hNeed = 0.0;
    CUDA_CHECK(cudaMemcpy(&hNeed, d.needDevice, sizeof(double), cudaMemcpyDeviceToHost));
    const float needScale = 1.0f + d.cfg.needGain * static_cast<float>(hNeed);
    if (d.wordVectors != nullptr) {
        const std::vector<float>* wv = d.wordVectors->find(token);
        if (wv != nullptr) {
            const int E = d.cfg.entryCount, dim = d.cfg.dim;
            std::vector<std::pair<float, int>> rank;
            rank.reserve(static_cast<std::size_t>(E));
            for (int i = 0; i < E; ++i) {
                double dot = 0.0, n2 = 0.0;
                for (int dd = 0; dd < dim; ++dd) {
                    dot += static_cast<double>((*wv)[static_cast<std::size_t>(dd)]) * static_cast<double>(d.hEntryBase[static_cast<std::size_t>(i) * dim + dd]);
                    n2 += static_cast<double>(d.hEntryBase[static_cast<std::size_t>(i) * dim + dd]) * static_cast<double>(d.hEntryBase[static_cast<std::size_t>(i) * dim + dd]);
                }
                const float c = static_cast<float>(dot / (std::sqrt(n2) + 1e-12));
                if (c > 0.0f) rank.emplace_back(c, i);
            }
            std::sort(rank.begin(), rank.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            const int kTop = std::min(d.cfg.entryTopK, static_cast<int>(rank.size()));
            if (kTop > 0) {
                const float topCos = rank[0].first;
                std::vector<int> idxs(static_cast<std::size_t>(kTop));
                std::vector<float> amps(static_cast<std::size_t>(kTop));
                for (int r = 0; r < kTop; ++r) {
                    const float c = rank[static_cast<std::size_t>(r)].first;
                    const float w = std::pow(c / (topCos + 1e-12f), d.cfg.entryPower);
                    idxs[static_cast<std::size_t>(r)] = rank[static_cast<std::size_t>(r)].second;
                    amps[static_cast<std::size_t>(r)] = d.cfg.entryScale * w * needScale;
                }
                int* dIdx = nullptr; float* dAmp = nullptr; float* dWv = nullptr;
                CUDA_CHECK(cudaMalloc(&dIdx, idxs.size() * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&dAmp, amps.size() * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&dWv, wv->size() * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(dIdx, idxs.data(), idxs.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dAmp, amps.data(), amps.size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dWv, wv->data(), wv->size() * sizeof(float), cudaMemcpyHostToDevice));
                k_applyWordVec<<<kTop, 256>>>(dim, kTop, dIdx, dAmp, dWv, d.entryAct, d.entryV);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFree(dIdx)); CUDA_CHECK(cudaFree(dAmp)); CUDA_CHECK(cudaFree(dWv));
                return;
            }
        }
    }
    const std::uint64_t key = routeKey(token);
    k_inject<<<1, 1>>>(d.E, d.dim, d.entryCount, key, d.entryAct, d.entryV, d.entryBase, needScale);
}

void tickDev(Dev& d) {
    const Config& cfg = d.cfg;
    const int N = d.N;
    ++d.globalTick;
    const int ED = N * d.deg;
    const int EE = d.E * d.edeg;
    const int blk = 256;
    if (cfg.emotionZone > 0) k_fatigueEma<<<1, 256>>>(d.E, d.entryAct, d.eMaDevice, cfg.fatigueEma);
    k_needUpdate<<<1, 256>>>(d.E, d.entryAct, d.needDevice, cfg.needRise, cfg.needDecay, cfg.needGain, cfg.needXRef);

    // 1) gather accumulation
    k_accumulate<<<ceilDiv(N, blk), blk>>>(N, d.inStart, d.inFrom, d.inEdgeIdx, d.innerW, d.innerSim, d.innerAct,
                                           d.eInStart, d.eInFrom, d.eInEdgeIdx, d.entryW, d.entrySim, d.entryAct, d.inp);
    // 2) activation + group max + softsat
    k_activate<<<cfg.groupCount, blk>>>(N, cfg.groupSize(), d.innerDecay, d.innerAct, d.inp, d.score, d.oldAct);
    // 3) topK via stable radix sort: score desc, tie idx asc
    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(d.sortTemp, d.sortTempBytes, d.score, d.sortedScore,
                                                         d.idxSrc, d.sortedIdx, N));
    CUDA_CHECK(cudaMemsetAsync(d.nextAct, 0, static_cast<std::size_t>(N) * sizeof(float)));
    k_applyTopK<<<ceilDiv(cfg.topK, 128), 128>>>(cfg.topK, d.sortedScore, d.sortedIdx, d.globalTick, d.nextAct);
    // 4) restore + normalize + dirty flags (uses new act in nextAct vs oldAct)
    k_restoreInner<<<ceilDiv(N, 8), 256>>>(N, d.dim, d.innerRestore, d.innerV, d.innerBase,
                                           d.nextAct, d.oldAct, cfg.simEps, d.dirtyInner);
    // swap innerAct and nextAct: old innerAct no longer needed; use nextAct as current
    std::swap(d.innerAct, d.nextAct);
    // 5) sim refresh
    const bool fullByInterval = (d.globalTick % static_cast<std::uint64_t>(cfg.simRefreshInterval)) == 0;
    if (fullByInterval || !cfg.simIncremental) {
        if (ED > 0) k_refreshFull<<<ceilDiv(ED, blk), blk>>>(ED, d.deg, d.innerTo, d.innerV, d.innerSim, d.dim);
        if (EE > 0) k_refreshFullEntry<<<ceilDiv(EE, blk), blk>>>(EE, d.edeg, d.entryTo, d.entryV, d.innerV, d.entrySim, d.dim);
    } else {
        if (ED > 0) k_refreshDirtyInner<<<ceilDiv(ED, blk), blk>>>(ED, d.deg, d.innerTo, d.innerV, d.innerSim, d.dim, d.dirtyInner);
        if (EE > 0) k_refreshDirtyEntry<<<ceilDiv(EE, blk), blk>>>(EE, d.edeg, d.entryTo, d.entryV, d.innerV, d.entrySim, d.dim, d.dirtyInner, d.dirtyEntry);
    }
    // 6) entry restore (before entry decay, matching CPU: act unchanged during tick)
    k_restoreInner<<<ceilDiv(d.E, 8), 256>>>(d.E, d.dim, d.entryRestore, d.entryV, d.entryBase,
                                             d.entryAct, d.oldEntryAct, cfg.simEps, d.dirtyEntry);
    // 7) plastic connections (use new innerAct)
    if (ED > 0) k_plasticInner<<<ceilDiv(ED, blk), blk>>>(ED, d.deg, d.innerTo, d.innerAct, d.innerW);
    if (EE > 0) k_plasticEntry<<<ceilDiv(EE, blk), blk>>>(EE, d.edeg, d.entryTo, d.entryAct, d.innerAct, d.entryW);
    // 8) entry decay; remember post-decay act for next tick delta
    k_entryDecay<<<ceilDiv(d.E, blk), blk>>>(d.E, d.entryAct, d.entryDecay);
    CUDA_CHECK(cudaMemcpyAsync(d.oldEntryAct, d.entryAct, static_cast<std::size_t>(d.E) * sizeof(float),
                               cudaMemcpyDeviceToDevice));

    // 9) Output boundary layer (spinal / motor edge), tick tail.
    k_outInput<<<ceilDiv(d.OC, 128), 128>>>(d.OC, d.F, cfg.reflectScale,
        d.rInStart, d.rInFrom, d.rInEdgeIdx, d.reflectW, d.reflectSim, d.entryAct,
        d.outConvTo, d.outConvW, d.outConvSim, d.innerAct, d.outInp);
    double hEma = 0.0;
    float fold = 1.0f;
    if (cfg.emotionZone > 0) {
        CUDA_CHECK(cudaMemcpy(&hEma, d.eMaDevice, sizeof(double), cudaMemcpyDeviceToHost));
        fold = std::min(2.0f, 1.0f + cfg.fatigueGain * static_cast<float>(hEma));
    }
    k_outActivate<<<cfg.outGroupCount(), blk>>>(d.OC, cfg.outGroupSize(),
        d.outDecay, d.outAct, d.outInp, d.outScore, d.outOldAct, fold);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(d.sortTemp, d.sortTempBytes,
                                                         d.outScore, d.outSortedScore,
                                                         d.outIdxSrc, d.outSortedIdx, d.OC));
    CUDA_CHECK(cudaMemsetAsync(d.outNextAct, 0, static_cast<std::size_t>(d.OC) * sizeof(float)));
    k_applyOutTopK<<<ceilDiv(cfg.outTopK, 128), 128>>>(cfg.outTopK, d.outSortedScore,
                                                       d.outSortedIdx, d.globalTick, d.outNextAct);
    std::swap(d.outAct, d.outNextAct);
    k_restoreOut<<<ceilDiv(d.OC, 8), 256>>>(d.OC, d.dim, d.outRestore, d.outV, d.outBase,
                                            d.outAct, d.outOldAct, cfg.simEps, d.dirtyOut);
    const int RE = d.E * d.R;
    const int CE = d.OC * d.F;
    if (fullByInterval || !cfg.simIncremental) {
        if (RE > 0) k_refreshFullReflect<<<ceilDiv(RE, blk), blk>>>(RE, d.R, d.reflectTo, d.entryV, d.outV, d.reflectSim, d.dim);
        if (CE > 0) k_refreshFullConv<<<ceilDiv(CE, blk), blk>>>(CE, d.F, d.outConvTo, d.innerV, d.outV, d.outConvSim, d.dim);
    } else {
        if (RE > 0) k_refreshDirtyReflect<<<ceilDiv(RE, blk), blk>>>(RE, d.R, d.reflectTo, d.entryV, d.outV, d.reflectSim, d.dim, d.dirtyEntry, d.dirtyOut);
        if (CE > 0) k_refreshDirtyConv<<<ceilDiv(CE, blk), blk>>>(CE, d.F, d.outConvTo, d.innerV, d.outV, d.outConvSim, d.dim, d.dirtyInner, d.dirtyOut);
    }
    if (RE > 0) k_plasticReflect<<<ceilDiv(RE, blk), blk>>>(RE, d.R, d.reflectTo, d.entryAct, d.outAct, d.reflectW);
    if (CE > 0) k_plasticConv<<<ceilDiv(CE, blk), blk>>>(CE, d.F, d.outConvTo, d.outAct, d.innerAct, d.outConvW);
}

struct Summary {
    double innerAct = 0, energy = 0, entryAct = 0;
    int topInnerIdx[5] = {}; float topInnerVal[5] = {}; int topInnerN = 0;
    int topEntryIdx[3] = {}; float topEntryVal[3] = {}; int topEntryN = 0;
    int dupPairs = 0; float minGap = 0.0f;
    int topOutIdx[3] = {}; float topOutVal[3] = {}; int topOutN = 0;
    int outDupPairs = 0; float outMinGap = 0.0f;
    int emoIdx[2] = {}; float emoVal[2] = {}; int emoN = 0;
    double eMa = 0.0;
};

Summary computeSummary(Dev& d) {
    Summary s;
    std::vector<float> innerAct(static_cast<std::size_t>(d.N));
    std::vector<float> entryAct(static_cast<std::size_t>(d.E));
    std::vector<float> outAct(static_cast<std::size_t>(d.OC));
    CUDA_CHECK(cudaMemcpy(innerAct.data(), d.innerAct, innerAct.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(entryAct.data(), d.entryAct, entryAct.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(outAct.data(), d.outAct, outAct.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<std::pair<float, int>> innerRank, entryRank;
    innerRank.reserve(static_cast<std::size_t>(d.N));
    for (int i = 0; i < d.N; ++i) {
        const float a = innerAct[static_cast<std::size_t>(i)];
        s.innerAct += static_cast<double>(a);
        s.energy += static_cast<double>(a) * static_cast<double>(a);
        if (a > 1e-6f) innerRank.emplace_back(a, i);
    }
    for (int i = 0; i < d.E; ++i) {
        const float a = entryAct[static_cast<std::size_t>(i)];
        s.entryAct += static_cast<double>(a);
        if (a > 1e-6f) entryRank.emplace_back(a, i);
    }
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    std::sort(innerRank.begin(), innerRank.end(), cmp);
    std::sort(entryRank.begin(), entryRank.end(), cmp);
    s.topInnerN = static_cast<int>(std::min<std::size_t>(innerRank.size(), 5));
    for (int k = 0; k < s.topInnerN; ++k) {
        s.topInnerIdx[k] = innerRank[static_cast<std::size_t>(k)].second;
        s.topInnerVal[k] = innerRank[static_cast<std::size_t>(k)].first;
    }
    s.topEntryN = static_cast<int>(std::min<std::size_t>(entryRank.size(), 3));
    for (int k = 0; k < s.topEntryN; ++k) {
        s.topEntryIdx[k] = entryRank[static_cast<std::size_t>(k)].second;
        s.topEntryVal[k] = entryRank[static_cast<std::size_t>(k)].first;
    }
    const std::size_t topN = static_cast<std::size_t>(s.topInnerN);
    if (topN >= 2) s.minGap = innerRank[0].first - innerRank[1].first;
    for (std::size_t k = 0; k + 1 < topN; ++k) {
        const float gap = innerRank[k].first - innerRank[k + 1].first;
        if (gap < s.minGap) s.minGap = gap;
        if (gap < kTopGapEps) ++s.dupPairs;
    }
    std::vector<std::pair<float, int>> outRank;
    outRank.reserve(static_cast<std::size_t>(d.OC));
    for (int o = 0; o < d.OC; ++o) {
        const float a = outAct[static_cast<std::size_t>(o)];
        if (a > 1e-6f) outRank.emplace_back(a, o);
    }
    std::sort(outRank.begin(), outRank.end(), cmp);
    s.topOutN = static_cast<int>(std::min<std::size_t>(outRank.size(), 3));
    for (int k = 0; k < s.topOutN; ++k) {
        s.topOutIdx[k] = outRank[static_cast<std::size_t>(k)].second;
        s.topOutVal[k] = outRank[static_cast<std::size_t>(k)].first;
    }
    const std::size_t outTopN = std::min<std::size_t>(outRank.size(), static_cast<std::size_t>(d.cfg.outTopK));
    if (outTopN >= 2) s.outMinGap = outRank[0].first - outRank[1].first;
    for (std::size_t k = 0; k + 1 < outTopN; ++k) {
        const float gap = outRank[k].first - outRank[k + 1].first;
        if (gap < s.outMinGap) s.outMinGap = gap;
        if (gap < kTopGapEps) ++s.outDupPairs;
    }
    if (d.cfg.emotionZone > 0) {
        struct Proj { int idx; float val; };
        std::vector<Proj> projs;
        for (int e = 0; e < d.cfg.emotionDirs; ++e) {
            double p = 0.0;
            for (int i = 0; i < d.cfg.emotionZone; ++i) {
                p += static_cast<double>(d.hEmotionDirs[static_cast<std::size_t>(e) * d.cfg.emotionZone + i]) *
                     static_cast<double>(outAct[static_cast<std::size_t>(i)]);
            }
            projs.push_back(Proj{e, static_cast<float>(p)});
        }
        std::sort(projs.begin(), projs.end(), [](const Proj& a, const Proj& b) {
            const float aa = std::fabs(a.val), bb = std::fabs(b.val);
            if (aa != bb) return aa > bb;
            return a.idx < b.idx;
        });
        s.emoN = static_cast<int>(std::min<std::size_t>(projs.size(), 2));
        for (int k = 0; k < s.emoN; ++k) {
            s.emoIdx[k] = projs[static_cast<std::size_t>(k)].idx;
            s.emoVal[k] = projs[static_cast<std::size_t>(k)].val;
        }
        CUDA_CHECK(cudaMemcpy(&s.eMa, d.eMaDevice, sizeof(double), cudaMemcpyDeviceToHost));
    }
    return s;
}

std::string gpuWebuiMeta(const Dev& d) {
    std::string b = "{";
    b += "\"seed\":" + std::to_string(d.seedForMeta);
    b += ",\"entryCount\":" + std::to_string(d.cfg.entryCount);
    b += ",\"innerCount\":" + std::to_string(d.cfg.innerCount);
    b += ",\"dim\":" + std::to_string(d.cfg.dim);
    b += ",\"outCount\":" + std::to_string(d.cfg.outCount);
    b += ",\"outTopK\":" + std::to_string(d.cfg.outTopK);
    b += ",\"emotionZone\":" + std::to_string(d.cfg.emotionZone);
    b += ",\"emotionDirs\":" + std::to_string(d.cfg.emotionDirs);
    b += ",\"ringCap\":512,\"every\":" + std::to_string(d.webuiEvery);
    b += ",\"paused\":" + std::string(d.webuiPaused ? "true" : "false");
    b += ",\"tick\":" + std::to_string(d.globalTick);
    b += ",\"tokenCount\":" + std::to_string(d.tokenCount);
    b += ",\"version\":\"VMIND004\"}";
    return b;
}

std::string gpuWebuiSample(const Dev& d, const std::string& token) {
    const Config& cfg = d.cfg;
    std::vector<float> inner(static_cast<std::size_t>(d.N)), entry(static_cast<std::size_t>(d.E)), out(static_cast<std::size_t>(d.OC));
    CUDA_CHECK(cudaMemcpy(inner.data(), d.innerAct, inner.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(entry.data(), d.entryAct, entry.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.data(), d.outAct, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double innerAct = 0.0, energy = 0.0, entryAct = 0.0;
    std::array<std::uint32_t, 16> hist{};
    std::vector<std::pair<float, int>> innerRank, outRank;
    innerRank.reserve(inner.size()); outRank.reserve(out.size());
    for (int i = 0; i < d.N; ++i) {
        const float a = inner[static_cast<std::size_t>(i)];
        innerAct += a; energy += static_cast<double>(a) * a;
        if (a > 1e-6f) innerRank.emplace_back(a, i);
        int bb = static_cast<int>(a * 16.0f); if (bb < 0) bb = 0; if (bb > 15) bb = 15;
        ++hist[static_cast<std::size_t>(bb)];
    }
    for (int i = 0; i < d.E; ++i) entryAct += entry[static_cast<std::size_t>(i)];
    for (int i = 0; i < d.OC; ++i) { const float a = out[static_cast<std::size_t>(i)]; if (a > 1e-6f) outRank.emplace_back(a, i); }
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
    os << "{\"tick\":" << d.globalTick;
    os << ",\"token\":\"" << esc << "\"";
    os << ",\"inner_act_sum\":" << innerAct;
    os << ",\"energy\":" << energy;
    os << ",\"entry_act\":" << entryAct;
    double hNeed = 0.0, hEma = 0.0;
    CUDA_CHECK(cudaMemcpy(&hNeed, d.needDevice, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hEma, d.eMaDevice, sizeof(double), cudaMemcpyDeviceToHost));
    os << ",\"need\":" << hNeed;
    os << ",\"e_ma\":" << hEma;
    os << ",\"top_inner\":[";
    for (std::size_t k = 0; k < innerRank.size() && k < 20; ++k) { if (k) os << ","; os << "{\"idx\":" << innerRank[k].second << ",\"act\":" << innerRank[k].first << "}"; }
    os << "],\"top_out\":[";
    for (std::size_t k = 0; k < outRank.size() && k < 8; ++k) { if (k) os << ","; os << "{\"idx\":" << outRank[k].second << ",\"act\":" << outRank[k].first << "}"; }
    os << "],\"emo\":[";
    for (int e = 0; e < cfg.emotionDirs; ++e) {
        double p = 0.0;
        for (int i = 0; i < cfg.emotionZone; ++i) {
            p += static_cast<double>(d.hEmotionDirs[static_cast<std::size_t>(e) * cfg.emotionZone + i]) * static_cast<double>(out[static_cast<std::size_t>(i)]);
        }
        if (e) os << ",";
        static const char* const names[8] = {"平静","警觉","兴奋","低落","亲近","回避","疲惫","好奇"};
        os << "{\"name\":\"" << names[e] << "\",\"proj\":" << p << "}";
    }
    os << "],\"hist\":[";
    for (int bb = 0; bb < 16; ++bb) { if (bb) os << ","; os << hist[static_cast<std::size_t>(bb)]; }
    os << "]}";
    return os.str();
}

std::string gpuWebuiUnit(const Dev& d, int id) {
    if (id < 0 || id >= d.cfg.innerCount) return "{}";
    const int dim = d.cfg.dim;
    std::vector<float> v(static_cast<std::size_t>(dim)), base(static_cast<std::size_t>(dim)), act(1);
    CUDA_CHECK(cudaMemcpy(v.data(), d.innerV + static_cast<std::size_t>(id) * dim, dim * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(base.data(), d.innerBase + static_cast<std::size_t>(id) * dim, dim * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(act.data(), d.innerAct + id, sizeof(float), cudaMemcpyDeviceToHost));
    std::ostringstream os;
    os << "{\"id\":" << id << ",\"act\":" << act[0];
    os << ",\"decay\":0,\"restore\":0,\"v\":[";
    for (int dd = 0; dd < dim; ++dd) { if (dd) os << ","; os << v[static_cast<std::size_t>(dd)]; }
    os << "],\"base\":[";
    for (int dd = 0; dd < dim; ++dd) { if (dd) os << ","; os << base[static_cast<std::size_t>(dd)]; }
    os << "]}";
    return os.str();
}

std::string shortenToken(const std::string& token) {
    const std::size_t kMaxBytes = 30;
    if (token.size() <= kMaxBytes) return token;
    return token.substr(0, kMaxBytes) + "...";
}

void printSummary(const Summary& s, const std::string& token, std::size_t tokenNo) {
    std::cout << "token#" << tokenNo << " \"" << shortenToken(token) << "\""
              << " inner_act=" << std::fixed << std::setprecision(4) << s.innerAct
              << " energy=" << s.energy
              << " entry_act=" << s.entryAct
              << " top_inner=[";
    for (int k = 0; k < s.topInnerN; ++k) {
        if (k != 0) std::cout << ", ";
        std::cout << s.topInnerIdx[k] << ":" << s.topInnerVal[k];
    }
    std::cout << "] top_entry=[";
    for (int k = 0; k < s.topEntryN; ++k) {
        if (k != 0) std::cout << ", ";
        std::cout << s.topEntryIdx[k] << ":" << s.topEntryVal[k];
    }
    std::cout << "] dup=" << s.dupPairs << " min_gap=" << std::scientific
              << std::setprecision(3) << s.minGap << std::defaultfloat;
    std::cout << " out_top=[";
    for (int k = 0; k < s.topOutN; ++k) {
        if (k != 0) std::cout << ", ";
        std::cout << s.topOutIdx[k] << ":" << s.topOutVal[k];
    }
    std::cout << "] out_dup=" << s.outDupPairs << " out_gap=" << std::scientific
              << std::setprecision(3) << s.outMinGap << std::defaultfloat;
    if (s.emoN > 0) {
        static const char* names[8] = {"平静", "警觉", "兴奋", "低落", "亲近", "回避", "疲惫", "好奇"};
        std::cout << " emo=[";
        for (int k = 0; k < s.emoN; ++k) {
            if (k != 0) std::cout << ", ";
            std::cout << names[s.emoIdx[k]] << ":" << std::fixed << std::setprecision(4) << s.emoVal[k];
        }
        std::cout << "]";
    }
    std::cout << "\n";
    std::cout.flush();
}

struct Options {
    int stepsPerToken = 8;
    int idleTicks = 0;
    std::uint64_t seed = 20250101ULL;
    bool quiet = false;
    std::string statePath;
    std::string wordVectorsPath;
    std::string vocabPath;
    std::string synonymsPath;
    std::string dumpInnerPath;
    int dumpAtTick = -1;
    bool dumpOut = false;
    bool webui = false;
    int webuiPort = 8765;
    int webuiEvery = 1;
    bool webuiExitOnEof = false;
    Config cfg;
};

void printUsage(std::ostream& os) {
    os << "Usage: vector_mind_gpu [options]\n"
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
       << "  --word-vectors PATH    word vector TSV (word<TAB>dim floats), optional\n"
       << "  --vocab PATH           word list path (optional)\n"
       << "  --synonyms PATH        synonym pairs TSV for tests (optional)\n"
       << "  --entry-topk N         entry units used by semantic router (default 32)\n"
       << "  --entry-power F        cosine weight exponent (default 2)\n"
       << "  --entry-scale F        max activation amplitude (default 0.95)\n"
       << "  --dump-inner PATH      write entry/inner activations (tests only)\n"
       << "  --dump-at-tick N       only dump when globalTick==N (-1 = end)\n"
       << "  --dump-out             also dump out slot activations\n"
       << "  --webui                start local read-only WebUI on 127.0.0.1:8765\n"
       << "  --webui-port N         WebUI port, 0 disables (default 8765)\n"
       << "  --webui-every N        sample every N ticks (default 1)\n"
       << "  --webui-exit-on-eof    exit after stdin EOF instead of serving\n"
       << "  --sim-refresh-mode M   full | incremental (default incremental)\n"
       << "  --sim-eps E            per-unit change threshold (default 1e-4)\n"
       << "  --sim-refresh-interval N  full refresh every N ticks (default 4)\n"
       << "  --quiet                suppress per-token state summaries\n"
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
    if (c.emotionZone > 0 && (c.emotionSparsity < 1 || c.emotionSparsity > c.emotionZone)) { err = "--emotion-sparsity must be in [1, emotion-zone]"; return false; }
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

void writeGpuDump(Dev& d, const Options& opt) {
    if (opt.dumpInnerPath.empty()) return;
    std::ofstream out(opt.dumpInnerPath);
    if (!out) return;
    std::vector<float> e(static_cast<std::size_t>(d.E)), in(static_cast<std::size_t>(d.N)), o;
    CUDA_CHECK(cudaMemcpy(e.data(), d.entryAct, e.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(in.data(), d.innerAct, in.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < e.size(); ++i) { if (i) out << ' '; out << e[i]; }
    out << "\n";
    for (std::size_t i = 0; i < in.size(); ++i) { if (i) out << ' '; out << in[i]; }
    out << "\n";
    if (opt.dumpOut) {
        o.resize(static_cast<std::size_t>(d.OC));
        CUDA_CHECK(cudaMemcpy(o.data(), d.outAct, o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < o.size(); ++i) { if (i) out << ' '; out << o[i]; }
        out << "\n";
    }
}

bool gpuReadLineNonBlocking(std::string& out) {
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

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quiet") { opt.quiet = true; continue; }
        if (arg == "--help" || arg == "-h") { printUsage(std::cout); return 0; }
        if (arg == "--debug") { std::cerr << "vector_mind_gpu: --debug is not supported in the GPU build\n"; return 2; }
        auto matches = [&](const char* name) {
            const std::string n(name);
            return arg == n || arg.rfind(n + "=", 0) == 0;
        };
        auto takeValue = [&](const char* name, std::string& value) -> bool {
            const std::string n(name);
            if (arg == n) { if (i + 1 >= argc) return false; value = argv[++i]; return true; }
            value = arg.substr(n.size() + 1); return true;
        };
        auto readInt = [&](const char* name, int& dst) -> bool {
            std::string value;
            if (!takeValue(name, value)) { std::cerr << "vector_mind_gpu: " << name << " needs a value\n"; return false; }
            if (!parseIntArg(value, dst)) { std::cerr << "vector_mind_gpu: invalid " << name << " value: " << value << "\n"; return false; }
            return true;
        };
        if (matches("--steps-per-token")) { int n = 0; if (!readInt("--steps-per-token", n) || n < 1) { std::cerr << "vector_mind_gpu: invalid --steps-per-token\n"; return 2; } opt.stepsPerToken = n; continue; }
        if (matches("--idle-ticks")) { int n = 0; if (!readInt("--idle-ticks", n) || n < 0 || n > 1000000) { std::cerr << "vector_mind_gpu: invalid --idle-ticks\n"; return 2; } opt.idleTicks = n; continue; }
        if (matches("--seed")) { std::string v; if (!takeValue("--seed", v)) { std::cerr << "vector_mind_gpu: --seed needs a value\n"; return 2; } std::uint64_t s = 0; if (!parseU64(v, s)) { std::cerr << "vector_mind_gpu: invalid --seed\n"; return 2; } opt.seed = s; continue; }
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
        if (matches("--reflect-scale")) { std::string v; if (!takeValue("--reflect-scale", v)) { std::cerr << "vector_mind_gpu: --reflect-scale needs a value\n"; return 2; } float sc = 0; if (!parseFloatArg(v, sc) || sc < 0) { std::cerr << "vector_mind_gpu: invalid --reflect-scale\n"; return 2; } opt.cfg.reflectScale = sc; continue; }
        if (matches("--emotion-zone")) { if (!readInt("--emotion-zone", opt.cfg.emotionZone)) return 2; continue; }
        if (matches("--emotion-dirs")) { if (!readInt("--emotion-dirs", opt.cfg.emotionDirs)) return 2; continue; }
        if (matches("--emotion-sparsity")) { if (!readInt("--emotion-sparsity", opt.cfg.emotionSparsity)) return 2; continue; }
        if (matches("--emotion-drift")) { std::string v; if (!takeValue("--emotion-drift", v)) { std::cerr << "vector_mind_gpu: --emotion-drift needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d < 0) { std::cerr << "vector_mind_gpu: invalid --emotion-drift\n"; return 2; } opt.cfg.emotionDrift = d; continue; }
        if (matches("--fatigue-ema")) { std::string v; if (!takeValue("--fatigue-ema", v)) { std::cerr << "vector_mind_gpu: --fatigue-ema needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d < 0 || d > 1) { std::cerr << "vector_mind_gpu: invalid --fatigue-ema\n"; return 2; } opt.cfg.fatigueEma = d; continue; }
        if (matches("--fatigue-gain")) { std::string v; if (!takeValue("--fatigue-gain", v)) { std::cerr << "vector_mind_gpu: --fatigue-gain needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d < 0 || d > 100) { std::cerr << "vector_mind_gpu: invalid --fatigue-gain\n"; return 2; } opt.cfg.fatigueGain = d; continue; }
        if (matches("--need-rise")) { std::string v; if (!takeValue("--need-rise", v)) { std::cerr << "vector_mind_gpu: --need-rise needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d < 0 || d > 1) { std::cerr << "vector_mind_gpu: invalid --need-rise\n"; return 2; } opt.cfg.needRise = d; continue; }
        if (matches("--need-decay")) { std::string v; if (!takeValue("--need-decay", v)) { std::cerr << "vector_mind_gpu: --need-decay needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d < 0 || d > 1) { std::cerr << "vector_mind_gpu: invalid --need-decay\n"; return 2; } opt.cfg.needDecay = d; continue; }
        if (matches("--need-gain")) { std::string v; if (!takeValue("--need-gain", v)) { std::cerr << "vector_mind_gpu: --need-gain needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d < 0 || d > 10) { std::cerr << "vector_mind_gpu: invalid --need-gain\n"; return 2; } opt.cfg.needGain = d; continue; }
        if (matches("--need-xref")) { std::string v; if (!takeValue("--need-xref", v)) { std::cerr << "vector_mind_gpu: --need-xref needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d <= 0 || d > 10) { std::cerr << "vector_mind_gpu: invalid --need-xref\n"; return 2; } opt.cfg.needXRef = d; continue; }
        if (matches("--word-vectors")) { std::string v; if (!takeValue("--word-vectors", v)) { std::cerr << "vector_mind_gpu: --word-vectors needs a path\n"; return 2; } opt.wordVectorsPath = v; continue; }
        if (matches("--vocab")) { std::string v; if (!takeValue("--vocab", v)) { std::cerr << "vector_mind_gpu: --vocab needs a path\n"; return 2; } opt.vocabPath = v; continue; }
        if (matches("--synonyms")) { std::string v; if (!takeValue("--synonyms", v)) { std::cerr << "vector_mind_gpu: --synonyms needs a path\n"; return 2; } opt.synonymsPath = v; continue; }
        if (matches("--entry-topk")) { int n = 0; if (!readInt("--entry-topk", n) || n < 1) { std::cerr << "vector_mind_gpu: invalid --entry-topk\n"; return 2; } opt.cfg.entryTopK = n; continue; }
        if (matches("--entry-power")) { std::string v; if (!takeValue("--entry-power", v)) { std::cerr << "vector_mind_gpu: --entry-power needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d <= 0 || d > 16) { std::cerr << "vector_mind_gpu: invalid --entry-power\n"; return 2; } opt.cfg.entryPower = d; continue; }
        if (matches("--entry-scale")) { std::string v; if (!takeValue("--entry-scale", v)) { std::cerr << "vector_mind_gpu: --entry-scale needs a value\n"; return 2; } float d = 0; if (!parseFloatArg(v, d) || d <= 0 || d > 2) { std::cerr << "vector_mind_gpu: invalid --entry-scale\n"; return 2; } opt.cfg.entryScale = d; continue; }
        if (matches("--dump-inner")) { std::string v; if (!takeValue("--dump-inner", v)) { std::cerr << "vector_mind_gpu: --dump-inner needs a path\n"; return 2; } opt.dumpInnerPath = v; continue; }
        if (matches("--dump-at-tick")) { int n = 0; if (!readInt("--dump-at-tick", n) || n < 0) { std::cerr << "vector_mind_gpu: invalid --dump-at-tick\n"; return 2; } opt.dumpAtTick = n; continue; }
        if (matches("--dump-out")) { opt.dumpOut = true; continue; }
        if (arg == "--webui") { opt.webui = true; continue; }
        if (arg == "--webui-exit-on-eof") { opt.webuiExitOnEof = true; continue; }
        if (matches("--webui-port")) { std::string v; if (!takeValue("--webui-port", v)) { std::cerr << "vector_mind_gpu: --webui-port needs a value\n"; return 2; } int n = 0; if (!parseIntArg(v, n) || n < 0 || n > 65535) { std::cerr << "vector_mind_gpu: invalid --webui-port\n"; return 2; } opt.webuiPort = n; if (n == 0) opt.webui = false; continue; }
        if (matches("--webui-every")) { std::string v; if (!takeValue("--webui-every", v)) { std::cerr << "vector_mind_gpu: --webui-every needs a value\n"; return 2; } int n = 0; if (!parseIntArg(v, n) || n < 1) { std::cerr << "vector_mind_gpu: invalid --webui-every\n"; return 2; } opt.webuiEvery = n; continue; }
        if (matches("--sim-refresh-mode")) {
            std::string v;
            if (!takeValue("--sim-refresh-mode", v)) { std::cerr << "vector_mind_gpu: --sim-refresh-mode needs a value\n"; return 2; }
            if (v == "full") opt.cfg.simIncremental = false;
            else if (v == "incremental") opt.cfg.simIncremental = true;
            else { std::cerr << "vector_mind_gpu: invalid --sim-refresh-mode: " << v << "\n"; return 2; }
            continue;
        }
        if (matches("--sim-eps")) { std::string v; if (!takeValue("--sim-eps", v)) { std::cerr << "vector_mind_gpu: --sim-eps needs a value\n"; return 2; } float e = 0; if (!parseFloatArg(v, e) || e < 0) { std::cerr << "vector_mind_gpu: invalid --sim-eps\n"; return 2; } opt.cfg.simEps = e; continue; }
        if (matches("--sim-refresh-interval")) { int n = 0; if (!readInt("--sim-refresh-interval", n) || n < 1) { std::cerr << "vector_mind_gpu: invalid --sim-refresh-interval\n"; return 2; } opt.cfg.simRefreshInterval = n; continue; }
        if (matches("--state")) {
            std::string v;
            if (!takeValue("--state", v)) { std::cerr << "vector_mind_gpu: --state needs a path\n"; return 2; }
            if (v.empty()) { std::cerr << "vector_mind_gpu: --state path must not be empty\n"; return 2; }
            opt.statePath = v;
            continue;
        }
        std::cerr << "vector_mind_gpu: unknown argument: " << arg << "\n";
        printUsage(std::cerr);
        return 2;
    }
    std::string cfgErr;
    if (!validateConfig(opt.cfg, cfgErr)) { std::cerr << "vector_mind_gpu: " << cfgErr << "\n"; return 2; }

    HostData h;
    std::uint64_t seed = opt.seed;
    std::uint64_t loadedGlobalTick = 0;
    std::uint64_t loadedTokenCount = 0;
    bool loadedFromSnapshot = false;
    if (!opt.statePath.empty()) {
        std::string err;
        const LoadStatus st = loadSnapshot(opt.statePath, opt.cfg, h, seed, loadedGlobalTick, loadedTokenCount, err);
        if (st == LoadStatus::Error) { std::cerr << "vector_mind_gpu: " << err << "\n"; return 1; }
        if (st == LoadStatus::Loaded) {
            loadedFromSnapshot = true;
            buildIncoming(opt.cfg, h);
        }
    }
    if (!loadedFromSnapshot) {
        buildHostData(opt.cfg, seed, h);
        loadedGlobalTick = 0;
        loadedTokenCount = 0;
    }
    WordVectors wordVecs;
    if (!opt.wordVectorsPath.empty()) {
        std::string werr;
        if (!wordVecs.load(opt.wordVectorsPath, opt.cfg.dim, werr)) {
            std::cerr << "vector_mind_gpu: " << werr << "\n";
            return 1;
        }
    }
    Dev dev;
    dev.cfg = opt.cfg;
    dev.allocAll();
    dev.uploadHost(h);
    if (!opt.wordVectorsPath.empty()) dev.wordVectors = &wordVecs;
    dev.seedForMeta = seed;
    dev.webuiEvery = opt.webuiEvery;
    GpuWebUI webui;
    if (opt.webui && opt.webuiPort > 0) {
        webui.every = opt.webuiEvery;
        if (!webui.start(opt.webuiPort)) {
            std::cerr << "vector_mind_gpu: cannot start WebUI on 127.0.0.1:" << opt.webuiPort << "\n";
            return 1;
        }
        std::cerr << "vector_mind_gpu: WebUI on http://127.0.0.1:" << opt.webuiPort << "/\n";
    }
    dev.globalTick = loadedGlobalTick;
    dev.tokenCount = loadedTokenCount;
    dev.hEmotionDirs = dev.cfg.emotionZone > 0 ? h.emotionDirs : std::vector<float>();
    (void)loadedFromSnapshot;

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    auto sample = [&](const std::string& tok) {
        if (opt.webui && opt.webuiEvery > 0 && (dev.globalTick % static_cast<std::uint64_t>(opt.webuiEvery)) == 0) {
            dev.cachedNeed = dev.cachedNeed;
            webui.record(gpuWebuiSample(dev, tok));
        }
    };
    auto pollWebui = [&]() {
        if (!opt.webui) return;
        webui.poll(gpuWebuiMeta(dev), [&](int id) { return gpuWebuiUnit(dev, id); });
    };
    std::string token;
    std::size_t tokenNo = static_cast<std::size_t>(dev.tokenCount);
    auto feed = [&](const std::string& token) {
        ++tokenNo;
        injectTokenDev(dev, token);
        if (opt.dumpAtTick == 0) writeGpuDump(dev, opt);
        if (!(opt.webui && webui.paused)) {
            for (int t = 0; t < opt.stepsPerToken; ++t) {
                tickDev(dev);
                CUDA_CHECK(cudaDeviceSynchronize());
                if (opt.dumpAtTick >= 0 && static_cast<int>(dev.globalTick) == opt.dumpAtTick) writeGpuDump(dev, opt);
                sample(token);
            }
        }
        dev.tokenCount = tokenNo;
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!opt.statePath.empty()) {
            HostData snapHost;
            downloadDeviceState(dev, snapHost);
            std::string err;
            if (!saveSnapshot(opt.statePath, opt.cfg, seed, dev.globalTick,
                              dev.tokenCount, snapHost, err)) {
                std::cerr << "vector_mind_gpu: " << err << "\n";
                std::exit(1);
            }
        }
        if (!opt.quiet) {
            Summary s = computeSummary(dev);
            printSummary(s, token, tokenNo);
        }
        pollWebui();
    };
    if (opt.webui) {
        std::string line;
        bool eof = false;
        while (!eof) {
            pollWebui();
            if (gpuReadLineNonBlocking(line)) {
                std::istringstream iss(line);
                std::string tok;
                while (iss >> tok) feed(tok);
            } else {
                pollfd pfd{0, POLLIN, 0};
                if (::poll(&pfd, 1, 20) > 0 && (pfd.revents & POLLHUP)) eof = true;
                else ::poll(nullptr, 0, 20);
            }
        }
        if (!opt.webuiExitOnEof) {
            for (;;) {
                pollWebui();
                ::poll(nullptr, 0, 50);
            }
        }
    } else {
        while (std::cin >> token) feed(token);
    }
    if (!opt.dumpInnerPath.empty() && opt.dumpAtTick < 0) writeGpuDump(dev, opt);
    if (opt.idleTicks > 0) {
        for (int t = 0; t < opt.idleTicks; ++t) tickDev(dev);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!opt.statePath.empty()) {
            HostData snapHost;
            downloadDeviceState(dev, snapHost);
            std::string err;
            if (!saveSnapshot(opt.statePath, opt.cfg, seed, dev.globalTick, dev.tokenCount, snapHost, err)) {
                std::cerr << "vector_mind_gpu: " << err << "\n";
                return 1;
            }
        }
        if (!opt.quiet) {
            Summary s = computeSummary(dev);
            printSummary(s, "(idle)", tokenNo);
        }
    }
    return 0;
}
