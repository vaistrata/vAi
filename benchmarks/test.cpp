// Regression test of Linear's Xe3 heuristic, xe3LinearPick() (vai/nodes/linear.h), on the Linear shapes of
// every model under models/.
//
//   1. picks    each shape's configuration against the one before the change (baselinePick()), for every
//               M from 1 to --maxM. The same configuration is the same pipeline: nothing to time.
//   2. timing   the shapes whose configuration changed, before and after in turns on one network: the
//               projection's GPU time, and the two outputs against each other.
//
// Exits with 1 when a shape is slower than --tolerance allows or its outputs differ.
#include "models/production/act/net.h"
#include "models/production/gemma3/net.h"
#include "models/production/gpt2/net.h"
#include "models/production/gr00t17/net.h"
#include "models/production/llama3/net.h"
#include "models/production/paligemma/net.h"
#include "models/production/pi0/net.h"
#include "models/production/pi05/net.h"
#include "models/experimental/da3/net.h"
#include "models/experimental/lfm2vl/net.h"
#include "models/experimental/qwen3vl/net.h"
#include "models/experimental/rtdetrv2/net.h"
#include "models/experimental/whisper/net.h"
#include "vai/groups/gated-feed-forward.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/rms-norm.h"
#include "eva-runtime.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace vai;
using namespace vai::node;
namespace production = model::production;
namespace experimental = model::experimental;


/////////////////////////////////////////////////////////////////////////////////////////
// The baseline: xe3LinearPick() as of 4502280, before the 8 x 4 grid moved from the
// 5 x 4 tile to the 3 x 4 one and the skew off the smaller grids. Keep it as it is.
/////////////////////////////////////////////////////////////////////////////////////////
Xe3Pick baselinePick(uint32_t M, uint32_t K, uint32_t N, bool padOk, bool glu = false)
{
    constexpr uint64_t threadsSplit = 256;   // split-K doubles while subgroups * split is below this ...
    constexpr uint32_t splitMinK = 512;      // ... and every split keeps at least this much K
    constexpr uint32_t splitMax = 16;
    constexpr double halfGrid = 0.95;    // score factor per axis with 2 subgroups instead of 4
    constexpr double tileMinK = 16.0;    // a tile needs uM * uN <= K / 16
    constexpr uint32_t longK = 8192;     // from here on I and W no longer fit the caches
    constexpr double long54Gain = 1.2;   // 5 x 4 in 8 x 4 subgroups when K >= longK and no split is needed

    auto ceilPow2 = [](uint32_t x) {
        uint32_t p = 1;
        while (p < x)
            p <<= 1;
        return p;
    };
    struct Grid
    {
        uint32_t sgM, sgN;
        double f;
    };

    const uint32_t m8 = ROUNDUP(M, 8u), n16 = ROUNDUP(N, 16u);
    double best = -1.0;
    uint32_t bSm = 1, bSn = 1, bUm = 1, bUn = 1, bGm = 1, bGn = 1, bSplit = 1;
    for (const Xe3Tile& t : xe3Tiles)
    {
        if (!t.searched || double(t.uM * t.uN) > std::max(1.0, K / tileMinK))
            continue;
        const bool long54 = t.uM == 5u && t.uN == 4u && K >= longK;
        const Grid grids[] = {
            { 8, 4, long54Gain }, { 4, 4, 1.0 }, { 4, 2, halfGrid }, { 2, 4, halfGrid }, { 2, 2, halfGrid * halfGrid }
        };
        uint32_t seen[5][2];
        uint32_t seenCount = 0;
        for (uint32_t g = long54 ? 0u : 1u; g < 5u; ++g)
        {
            // No more subgroups than the problem has tiles.
            const uint32_t sm = std::min(grids[g].sgM, ceilPow2(CEIL_DIV(M, 8u * t.uM)));
            const uint32_t sn = std::min(grids[g].sgN, ceilPow2(CEIL_DIV(N, 16u * t.uN)));
            bool dup = false;
            for (uint32_t i = 0; i < seenCount; ++i)
                dup = dup || (seen[i][0] == sm && seen[i][1] == sn);
            if (dup)
                continue;
            seen[seenCount][0] = sm;
            seen[seenCount++][1] = sn;

            const uint32_t tm = sm * t.uM * 8u, tn = sn * t.uN * 16u;    // workgroup tile
            const uint32_t gm = CEIL_DIV(M, tm), gn = CEIL_DIV(N, tn);   // workgroups along M and N
            if ((tm >= 2u * m8 && t.uM > 1u) || (tn >= 2u * n16 && t.uN > 1u))
                continue;   // the tile alone is twice the problem
            const uint64_t subgroups = uint64_t(gm) * gn * sm * sn;
            uint32_t split = 1;
            while (subgroups * split < threadsSplit && split < splitMax && K / (split * 2u) >= splitMinK)
                split *= 2u;
            if (grids[g].sgM == 8u && (split > 1u || sm < 8u))
                continue;
            if (glu && split == 1u && t.uN % 2u != 0u)
                continue;   // the GLU store needs gate and up tiles in pairs
            const double score =
                grids[g].f * xe3Fit(M, N, { .sgM = sm, .sgN = sn, .uM = t.uM, .uN = t.uN, .split = split });
            if (best < 0.0 || score > best * 1.0001)
            {
                best = score;
                bSm = sm;
                bSn = sn;
                bUm = t.uM;
                bUn = t.uN;
                bGm = gm;
                bGn = gn;
                bSplit = split;
            }
        }
    }

    Xe3Pick p = {
        .sgM = bSm,
        .sgN = bSn,
        .uM = bUm,
        .uN = bUn,
        .kUnroll = (K / bSplit >= 32u) ? 2u : 1u,
        .split = bSplit,
        .order = (bGm > 1u && bGn > 1u) ? 1u : 0u,
        .prefetch = 1,   // prefetch and the split barrier: always (measured in the node, weights not cached)
        .padI = 0,
        .skew = 0,
        .smod = 0
    };
    // Activation rows K apart collide in the cache when K is a large multiple
    // of 2048: pad them, or skew k as a fallback.
    if (K >= longK && K % 2048u == 0u && M >= 64u)
    {
        if (padOk)
        {
            p.padI = 64;
            if (bSm == 8u)
                p.kUnroll = 1;   // the long-K choice runs best with kUnroll 1
        }
        else if (K >= 16384u && bSm >= 2u && bSplit == 1u)
        {
            p.kUnroll = 1;
            p.skew = (bSm >= 4u) ? 2u : 1u;
            p.smod = (bSm >= 4u) ? 4u : 0u;
        }
    }
    return p;
}

bool samePick(const Xe3Pick& a, const Xe3Pick& b)
{
    auto fields = [](const Xe3Pick& p) {
        return std::tie(
            p.sgM, p.sgN, p.uM, p.uN, p.kUnroll, p.split, p.order, p.prefetch, p.padI, p.skew, p.smod);
    };
    return fields(a) == fields(b);
}


std::string pickName(const Xe3Pick& p)
{
    char text[96];
    snprintf(
        text, sizeof(text), "%ux%u %ux%u k%u s%u skew%u/%u", p.sgM, p.sgN, p.uM, p.uN, p.kUnroll, p.split, p.skew, p.smod);
    return text;
}


/////////////////////////////////////////////////////////////////////////////////////////
// The models' Linear shapes
/////////////////////////////////////////////////////////////////////////////////////////
struct Shape
{
    uint32_t K, N;
    bool glu;    // a gated FFN's first projection
    bool down;   // an FFN's last projection, what the timing network runs

    auto operator<=>(const Shape&) const = default;
};

using Shapes = std::map<Shape, std::set<std::string>>;   // and the models that have them


// Both QKV layouts, whichever the model runs: a layout it does not run only adds shapes.
void addStack(Shapes& shapes, const std::string& model, const TransformerConfig& trf, bool gated, uint32_t vocabSize = 0)
{
    const uint32_t D = trf.embedDim, H = trf.ffnHiddenDim;
    const uint32_t q = trf.numQHeads * trf.headDim, kv = trf.numKVHeads * trf.headDim;

    shapes[{ D, q, false, false }].insert(model);
    shapes[{ D, kv, false, false }].insert(model);
    shapes[{ D, q + 2 * kv, false, false }].insert(model);
    shapes[{ q, D, false, false }].insert(model);
    shapes[{ D, gated ? 2 * H : H, gated, false }].insert(model);
    shapes[{ H, D, false, true }].insert(model);
    if (vocabSize > 0)
        shapes[{ D, vocabSize, false, false }].insert(model);
}


Shapes modelShapes()
{
    Shapes shapes;

    for (const auto& c : { production::llama3::ModelConfig::_3_2_1B(), production::llama3::ModelConfig::_3_2_3B() })
        addStack(shapes, std::string("llama") + c.variant, c.trf, true, c.vocabSize);

    for (const auto& c : { production::gemma3::ModelConfig::_270M(),
                           production::gemma3::ModelConfig::_1B(),
                           production::gemma3::ModelConfig::_4B(),
                           production::gemma3::ModelConfig::_12B() })
    {
        addStack(shapes, std::string("gemma3-") + c.variant, c.language, true, c.vocabSize);
        if (c.vision)
            addStack(shapes, std::string("gemma3-") + c.variant, *c.vision, false);
    }

    for (const auto& c : { production::gpt2::ModelConfig::_124M(),
                           production::gpt2::ModelConfig::_355M(),
                           production::gpt2::ModelConfig::_774M(),
                           production::gpt2::ModelConfig::_1_5B() })
        addStack(shapes, std::string("gpt2-") + c.variant, c.trf, false, c.vocabSize);

    {
        const auto c = production::paligemma::ModelConfig::_3B_224();
        addStack(shapes, "paligemma", c.vision, false);
        addStack(shapes, "paligemma", c.language, true, c.vocabSize);
    }
    {
        const auto c = production::pi0::ModelConfig::get();
        addStack(shapes, "pi0", c.vision, false);
        addStack(shapes, "pi0", c.language, true);
        addStack(shapes, "pi0", c.action, true);
    }
    {
        const auto c = production::pi05::ModelConfig::get();
        addStack(shapes, "pi0.5", c.vision, false);
        addStack(shapes, "pi0.5", c.language, true);
        addStack(shapes, "pi0.5", c.action, true);
    }
    {
        const production::gr00t17::ModelConfig c{};
        addStack(shapes, "gr00t17", c.vision, false);
        addStack(shapes, "gr00t17", c.language, true);
        addStack(shapes, "gr00t17", c.context, false);
        addStack(shapes, "gr00t17", c.action, false);
    }
    {
        const production::act::ModelConfig c{};
        addStack(
            shapes,
            "act",
            { .embedDim = c.embedDim, .headDim = c.embedDim / c.numHeads, .ffnHiddenDim = c.ffnHiddenDim },
            false);
    }

    for (const auto& c : { experimental::qwen3vl::ModelConfig::_2B(),
                           experimental::qwen3vl::ModelConfig::_4B(),
                           experimental::qwen3vl::ModelConfig::_8B() })
    {
        addStack(shapes, std::string("qwen3vl-") + c.variant, c.vision, false);
        addStack(shapes, std::string("qwen3vl-") + c.variant, c.language, true, c.vocabSize);
    }

    for (const auto& c : { experimental::lfm2vl::ModelConfig::_450M(),
                           experimental::lfm2vl::ModelConfig::_1_6B(),
                           experimental::lfm2vl::ModelConfig::_3B() })
    {
        addStack(shapes, std::string("lfm2vl-") + c.variant, c.vision, false);
        addStack(shapes, std::string("lfm2vl-") + c.variant, c.language, true, c.vocabSize);
    }

    for (const auto& c : { experimental::whisper::ModelConfig::tiny(),
                           experimental::whisper::ModelConfig::base(),
                           experimental::whisper::ModelConfig::small(),
                           experimental::whisper::ModelConfig::medium(),
                           experimental::whisper::ModelConfig::largeV3() })
        addStack(shapes, std::string("whisper-") + c.variant, c.decoder, false, c.vocabSize);

    for (const auto& c : { experimental::da3::ModelConfig::small(),
                           experimental::da3::ModelConfig::base(),
                           experimental::da3::ModelConfig::monoLarge() })
        addStack(shapes, std::string("da3-") + c.variant, c.trf, false);

    for (const auto& c : { experimental::rtdetrv2::ModelConfig::small(), experimental::rtdetrv2::ModelConfig::xlarge() })
    {
        const auto& e = c.encoderLayerCfg;
        addStack(
            shapes,
            std::string("rtdetrv2-") + c.variant,
            { .embedDim = e.embedDim, .headDim = e.headDim, .ffnHiddenDim = e.ffnHiddenDim },
            false);
    }
    return shapes;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Timing: a decoder block's gated FFN, whose last projection has the shape under test. Its
// input is just written and its residual is wired, as in the models.
/////////////////////////////////////////////////////////////////////////////////////////
struct FfnNet : public NeuralNet
{
    node::RmsNorm norm;
    group::GatedFeedForward ffn;

    FfnNet(const NeuralNetConfig& netCfg, uint32_t K, uint32_t N)
    : NeuralNet(netCfg)
    , norm({ .eps = 1e-6f })
    , ffn({ .inDim = N, .hiddenDim = K, .outDim = N, .actType = ActType::GeluTanh, .fuseGlu = true })
    {
        // clang-format off
        input("in") - norm - ffn - output("out", Dtype::Fp16);
        norm - "residual"/ffn;
        // clang-format on
    }

    template <FixedString Name>
    void defineProfileTags(ProfileTagger& tag)
    {
        tag(ffn.out, "down");
    }
};


Tensor randomTensor(uint32_t rows, uint32_t cols, float scale)
{
    uint32_t state = rows * 31u + cols;
    std::vector<float> values(size_t(rows) * cols);
    for (float& v : values)
    {
        state = state * 1664525u + 1013904223u;
        v = (float(state >> 16) / 32768.0f - 1.0f) * scale;
    }
    Tensor tensor({ rows, cols }, Dtype::Fp16);
    tensor.setFloats(std::move(values));
    return tensor;
}


float halfToFloat(uint16_t h)
{
    const int exponent = (h >> 10) & 31, fraction = h & 1023;
    const float magnitude = exponent == 31 ? (fraction ? NAN : INFINITY)
                            : exponent == 0 ? std::ldexp(float(fraction), -24)
                                            : std::ldexp(float(fraction + 1024), exponent - 25);
    return (h >> 15) ? -magnitude : magnitude;
}


struct Timing
{
    double before, after;   // ms, the median round's
    double difference;      // the largest difference of the outputs, relative to the largest output
};


double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}


Timing timeShape(FfnNet& net, uint32_t M, uint32_t N, const Xe3Pick& before, int rounds, int reps)
{
    Tensor in = randomTensor(M, N, 1.0f), out;
    std::vector<double> ms[2];
    std::vector<float> values[2];

    for (int round = 0; round < rounds; ++round)
        for (int turn = 0; turn < 2; ++turn)
        {
            const int side = (round + turn) % 2;   // 0: before, 1: after
            net.sync();
            if (side == 0)
                net.ffn.out.setXe3Tune(
                    { .wgSgM = before.sgM,
                      .wgSgN = before.sgN,
                      .uM = before.uM,
                      .uN = before.uN,
                      .kUnroll = before.kUnroll,
                      .order = before.order,
                      .pf = before.prefetch,
                      .skew = before.skew,
                      .smod = before.smod },
                    before.split);
            else
                net.ffn.out.clearXe3Tune();
            net.invalidateCommandBuffer();

            auto run = [&](int n) {
                for (int i = 0; i < n; ++i)
                    net({ { "in", in } }, { { "out", &out } }, false);
                net.sync();
            };
            run(2);
            net.resetProfileRecords();
            run(reps);
            ms[side].push_back(net.getGpuTimeMs("down"));

            if (round == 0)
            {
                const uint16_t* data = out.getData<uint16_t>();   // fp16, as the net writes it
                values[side].resize(size_t(M) * N);
                std::transform(data, data + values[side].size(), values[side].begin(), halfToFloat);
            }
        }

    double largest = 0.0, difference = 0.0;
    for (size_t i = 0; i < values[0].size(); ++i)
    {
        const double d = std::fabs(double(values[0][i]) - values[1][i]);
        largest = std::max(largest, std::fabs(double(values[0][i])));
        difference = std::isfinite(d) ? std::max(difference, d) : INFINITY;
    }
    return { median(ms[0]), median(ms[1]), largest > 0.0 ? difference / largest : INFINITY };
}


void usage(const char* argv0)
{
    fprintf(stderr, "usage: %s [M ...] [--maxM N] [--tolerance R] [--rounds N] [--reps N]\n", argv0);
    fprintf(stderr, "  M            rows to time (default: prompt lengths, pi0's 304, pi0.5's 666 and 922, gr00t17's 561)\n");
    fprintf(stderr, "  --maxM       picks are compared for M = 1 .. N (default: 2048)\n");
    fprintf(stderr, "  --tolerance  slowdown that fails a shape (default: 0.05)\n");
    fprintf(stderr, "  --rounds     turns of before and after (default: 3)\n");
    fprintf(stderr, "  --reps       runs a turn (default: 8)\n");
}


int main(int argc, char** argv)
{
    std::vector<uint32_t> lengths;
    uint32_t maxM = 2048;
    double tolerance = 0.05;
    int rounds = 3, reps = 8;

    for (int i = 1; i < argc; ++i)
    {
        const bool option = !strncmp(argv[i], "--", 2);
        const char* value = !option ? argv[i] : i + 1 < argc ? argv[i + 1] : "";
        char* end = nullptr;
        const double number = strtod(value, &end);
        const bool valid = end != value && *end == '\0' && number > 0.0;
        if (valid && !option)
            lengths.push_back(uint32_t(number));
        else if (valid && !strcmp(argv[i], "--maxM"))
            maxM = uint32_t(number), ++i;
        else if (valid && !strcmp(argv[i], "--tolerance"))
            tolerance = number, ++i;
        else if (valid && !strcmp(argv[i], "--rounds"))
            rounds = int(number), ++i;
        else if (valid && !strcmp(argv[i], "--reps"))
            reps = int(number), ++i;
        else
        {
            usage(argv[0]);
            return 1;
        }
    }
    if (lengths.empty())
        lengths = { 1, 32, 64, 128, 256, 304, 384, 448, 512, 561, 666, 922, 1024, 2048 };
    maxM = std::max(maxM, *std::max_element(lengths.begin(), lengths.end()));   // a timed M is a compared one

    eva::Device device = getVaiDevice();
    printf("device: vendorID 0x%04x, deviceID 0x%04x\n", device.vendorID(), device.deviceID());
    if (device.architectureID() != eva::Architecture::INTEL_XE3 || !intelBlock2dDriver())
    {
        fprintf(stderr, "error: not the Xe3 path; it needs the fork's driver and ANV_CMAT_BLOCK2D=1\n");
        return 1;
    }

    // A shape in the measured table keeps its row whatever the heuristic says.
    auto choose = [](uint32_t M, const Shape& s) { return xe3LinearChoose(M, s.K, s.N, s.glu).cfg; };
    auto before = [&](uint32_t M, const Shape& s) {
        const Xe3Pick now = choose(M, s);
        return samePick(now, xe3LinearPick(M, s.K, s.N, false, s.glu)) ? baselinePick(M, s.K, s.N, false, s.glu) : now;
    };

    // 1. Picks
    const Shapes shapes = modelShapes();
    std::set<std::string> models;
    std::vector<Shape> changed;
    size_t compared = 0, changedCount = 0;
    bool failed = false;

    printf("\n shapes whose configuration changed, M = 1 .. %u\n", maxM);
    for (const auto& [shape, users] : shapes)
    {
        models.insert(users.begin(), users.end());
        uint32_t count = 0, first = 0, last = 0;
        for (uint32_t M = 1; M <= maxM; ++M)
        {
            ++compared;
            if (samePick(before(M, shape), choose(M, shape)))
                continue;
            first = count++ ? first : M;
            last = M;
        }
        if (count == 0)
            continue;
        changedCount += count;
        std::string names;
        for (const std::string& user : users)
            names += (names.empty() ? "" : ", ") + user;
        printf(
            "  K %5u  N %5u  %4u of %u M (%u .. %u)  %s\n", shape.K, shape.N, count, maxM, first, last, names.c_str());
        if (shape.down)
            changed.push_back(shape);
        else
        {
            printf("  error: not an FFN's last projection, which is all the timing covers\n");
            failed = true;
        }
    }
    printf(
        " %zu models, %zu (K, N), %zu shapes: %zu changed, %zu the same\n",
        models.size(),
        shapes.size(),
        compared,
        changedCount,
        compared - changedCount);

    // 2. Timing
    constexpr double maxDifference = 5e-3;   // a few fp16 steps of the largest output
    auto pool = std::make_shared<PipelinePool>(device);
    int timed = 0, faster = 0, slower = 0;

    printf("\n %d turns of %d runs, the projection's GPU time, median\n", rounds, reps);
    printf(
        " %5s %6s %5s  %9s  %9s  %7s  %8s  %-26s %s\n",
        "M", "K", "N", "before ms", "after ms", "change", "output", "before", "after");
    printf("────────────────────────────────────────────────────────────────────────────────────────────────────────────\n");
    for (const Shape& shape : changed)
    {
        const auto [K, N, glu, down] = shape;
        // clang-format off
        FfnNet net({
            .device = device,
            .pipelinePool = pool,
            .wDefaultDtype = Dtype::Fp16,
            .oDefaultDtype = Dtype::Fp16,
        }, K, N);
        // clang-format on
        net.norm["scale"] = Tensor({ N }, Dtype::Fp32).setFloats(std::vector<float>(N, 1.0f));
        net.ffn.gateValue["weight"] = randomTensor(2 * K, N, 1.0f / std::sqrt(float(N)));
        net.ffn.out["weight"] = randomTensor(N, K, 1.0f / std::sqrt(float(K)));
        net.enableProfile<"profile0">();

        for (uint32_t M : lengths)
        {
            const Xe3Pick old = before(M, shape), now = choose(M, shape);
            if (samePick(old, now))
                continue;
            const Timing t = timeShape(net, M, N, old, rounds, reps);
            const double change = t.after / t.before - 1.0;
            const bool slow = change > tolerance, wrong = !(t.difference <= maxDifference);
            ++timed;
            slower += slow;
            faster += change < -tolerance;
            failed = failed || slow || wrong;
            printf(
                " %5u %6u %5u  %9.3f  %9.3f  %+6.1f%%  %8.1e  %-26s %s%s%s\n",
                M,
                K,
                N,
                t.before,
                t.after,
                100.0 * change,
                t.difference,
                pickName(old).c_str(),
                pickName(now).c_str(),
                slow ? "  SLOWER" : "",
                wrong ? "  OUTPUT DIFFERS" : "");
            fflush(stdout);
        }
        net.sync();
    }
    printf(
        "\n %d timed: %d faster, %d slower by more than %.0f%%\n %s\n",
        timed,
        faster,
        slower,
        100.0 * tolerance,
        failed ? "FAIL" : "pass");
    return failed ? 1 : 0;
}
