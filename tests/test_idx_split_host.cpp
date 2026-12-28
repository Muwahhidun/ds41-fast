// DS41_IDX_SPLIT host checks: the planner finds the cheapest cut whose parts fit the exchange
// (against every contiguous cut), the ranks agree on one cover of the rows, and each
// rank's row groups are groups of the full batch.
#include "ds41_decode_graph.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <utility>
#include <vector>

using namespace ds41::runtime;
namespace {
int failures = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::printf(__VA_ARGS__);                          \
            std::printf("\n");                                 \
            ++failures;                                        \
        }                                                      \
    } while (0)

struct Batch {
    std::vector<int> rows, len; // per request: verify rows, history length
    std::vector<int32_t> slots, pos;
    void build() {
        slots.clear();
        pos.clear();
        for (size_t r = 0; r < rows.size(); ++r)
            for (int i = 0; i < rows[r]; ++i) {
                slots.push_back(static_cast<int32_t>(r) * 3 + 1);
                pos.push_back(len[r] - rows[r] + i);
            }
    }
};

// Enumerate contiguous partitions independently of the dynamic program.
int64_t best_cut(const Batch& b, int cap, int world, size_t first = 0) {
    if (first == b.rows.size()) return 0;
    if (!world) return INT64_MAX;
    int64_t cost = 0, best = INT64_MAX;
    int rows = 0;
    for (size_t i = first; i < b.rows.size(); ++i) {
        rows += b.rows[i];
        if (rows > cap) break;
        cost += idx_split_cost(b.len[i], b.rows[i]);
        best = std::min(best, std::max(cost, best_cut(b, cap, world - 1, i + 1)));
    }
    return best;
}

using Groups = std::set<std::pair<int, int>>; // [first, end) rows of each group, batch-relative

Groups groups_of(const LctxQueryGroups* tiles, int n_tiles, int capacity) {
    Groups out;
    for (int t = 0; t < n_tiles; ++t)
        for (int g = 0; g < tiles[t].count; ++g)
            out.insert({t * capacity + tiles[t].first[g], t * capacity + tiles[t].first[g + 1]});
    return out;
}

void check(Batch& b, const char* what) {
    b.build();
    const int M = static_cast<int>(b.slots.size());
    const int longest = *std::max_element(b.len.begin(), b.len.end());
    int64_t total = 0;
    for (size_t i = 0; i < b.rows.size(); ++i) total += idx_split_cost(b.len[i], b.rows[i]);
    for (int w = 1; w <= ds41::kWorldSize; ++w) {
        const auto best = best_cut(b, (M + 1) / 2, w);
        const bool want = w > 1 && M >= 9 && M <= 64 && longest >= 65536 && best != INT64_MAX &&
            4 * best <= 3 * total && total - best >= 5 * 65536;
        int64_t worst = 0;
        int covered = 0;
        const int cap = M % 2 ? 16 : 32;
        LctxQueryGroups full[kLctxMaxTiles], part[kLctxMaxTiles];
        const int tiles = pack_lctx_query_groups(b.slots.data(), M, cap, full, kLctxMaxTiles);
        const Groups all = groups_of(full, tiles, cap);
        Groups joined;
        const auto leader = plan_idx_split(b.slots.data(), b.pos.data(), M, w, 0);
        for (int r = 0; r < w; ++r) {
            const auto p = plan_idx_split(b.slots.data(), b.pos.data(), M, w, r);
            CHECK(p.active == want, "%s M=%d w=%d r=%d active=%d", what, M, w, r, p.active);
            if (!p.active) continue;
            CHECK(p.rank == r && p.world == w && p.total == M, "wrong rank or shape");
            const int a = p.bounds[r], end = p.bounds[r + 1];
            CHECK(a == covered && end >= a && end - a <= p.cap() && end <= M, "bad range");
            CHECK(p.bytes() == size_t((M + 1) / 2) * 516 * 4, "packet size");
            int32_t pos[kDecodeGraphMaxM]{};
            std::copy(b.pos.begin(), b.pos.end(), pos);
            p.stage(pos);
            CHECK(std::equal(pos + p.cuts, pos + p.cuts + w + 1, leader.bounds), "rank cuts differ");
            for (int i = 0; i < M; ++i) {
                CHECK(pos[i] == b.pos[i], "overwrote input position");
                CHECK(pos[p.masked + i] == (a <= i && i < end ? pos[i] : 0), "masked row %d", i);
            }
            int64_t cost = 0;
            int start = 0;
            for (size_t i = 0; i < b.rows.size(); ++i) {
                if (a <= start && start < end) cost += idx_split_cost(b.len[i], b.rows[i]);
                start += b.rows[i];
                CHECK(start <= end || start - b.rows[i] >= end, "cut inside a request");
            }
            worst = std::max(worst, cost);
            covered = end;
            const int n = pack_lctx_query_groups(b.slots.data(), M, cap, part, kLctxMaxTiles, a, end);
            CHECK(n == tiles, "tile count");
            for (const auto& g : groups_of(part, n, cap)) {
                CHECK(g.first >= a && g.second <= end, "group outside cut");
                CHECK(joined.insert(g).second, "duplicate group");
            }
        }
        if (want) CHECK(covered == M && worst == best && joined == all, "incomplete or suboptimal cut");
    }
}
} // namespace

int main() {
    unsetenv("DS41_IDX_SPLIT");
    CHECK(!idx_split_enabled(), "default on");
    setenv("DS41_IDX_SPLIT", "10", 1);
    CHECK(!idx_split_enabled(), "invalid setting");
    setenv("DS41_IDX_SPLIT", "1", 1);
    CHECK(idx_split_enabled(), "cannot enable");
    unsetenv("DS41_IDX_SPLIT");
    DecodeGraphKey base{}, split{};
    split.longctx_flags = IdxSplit::graph_bit;
    for (auto seg : {kDecodeGraphSegmentFull, kDecodeGraphSegmentB, kDecodeGraphSegmentC})
        CHECK(!(make_decode_graph_segment_key(base, seg, 0) == make_decode_graph_segment_key(split, seg, 0)),
              "split graph aliases regular graph");
    for (Batch b : {Batch{{4,4}, {65536,65536}, {}, {}}, Batch{{5,4}, {65536,65536}, {}, {}},
                    Batch{{4,4,4}, {500000,1024,1024}, {}, {}}, Batch{{6,3}, {90000,90000}, {}, {}},
                    Batch{{16,16,16,16}, {65536,65536,65536,65536}, {}, {}},
                    Batch{{32,33}, {65536,65536}, {}, {}}}) check(b, "boundary");
    // Four requests of four rows: one request per rank fits, although a cheaper-looking
    // cut puts three of them, 12 rows, on one rank (more than the 8 a part may hold).
    std::vector<int> lens = {58000, 97000, 145000, 319000};
    int orders = 0;
    do {
        Batch b{{4, 4, 4, 4}, lens, {}, {}};
        check(b, "four requests of four rows");
        ++orders;
    } while (std::next_permutation(lens.begin(), lens.end()));

    std::mt19937 rng(7);
    int cases = 0;
    for (; cases < 30000; ++cases) {
        Batch b;
        const int n = 2 + static_cast<int>(rng() % 9);
        for (int i = 0; i < n; ++i) {
            b.rows.push_back(1 + static_cast<int>(rng() % 8));
            b.len.push_back(rng() % 4 == 0 ? 1000 + static_cast<int>(rng() % 20000) : 20000 + static_cast<int>(rng() % 320000));
        }
        if (rng() % 5 == 0) std::fill(b.len.begin(), b.len.end(), b.len[0]); // ties
        check(b, "random batch");
    }
    if (failures) {
        std::printf("test_idx_split_host: %d failures\n", failures);
        return 1;
    }
    std::printf("test_idx_split_host: %d orders and %d random batches OK\n", orders, cases);
    return 0;
}
