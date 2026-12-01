#include "warm_ntu.hpp"
#include "coarse.hpp"
#include "bank.hpp"

#include <omp.h>
#include <array>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>

namespace hullscout {
constexpr int local_route_width = 1024;
constexpr int side_bytes = 48;
constexpr int side_dimension = 4 * side_bytes;
constexpr int side_budget_limit = 200;

struct Point {
    std::string name;
    int main, side, verify, rc_base;
};
struct Result {
    std::array<Hit, k> top{};
    Time route;
    int rc = 0, main_slots = 0, side_slots = 0, main_exact = 0, side_exact = 0, repeat = 0,
        found = 0;
    int64_t total_ns = 0, coarse_ns = 0, project_ns = 0, side_scan_ns = 0, side_lut_ns = 0,
            side_exact_ns = 0, main_scan_ns = 0, main_lut_ns = 0;
};

template <int Capacity> class Collector final : public faiss::SIMDResultHandler {
    const idx_t* ids = nullptr;
    const float* norm = nullptr;
    int rows = 0, offset = 0;
    __m512 inverse, base;
    void scores(int start, __m256i packed) {
        const auto values = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(packed));
        const auto half_norm = _mm512_loadu_ps(norm + start);
        const auto scores = _mm512_fmadd_ps(values, inverse, _mm512_add_ps(base, half_norm));
        uint32_t selected = low_bits(rows - start) &
                            _mm512_cmp_ps_mask(scores, _mm512_set1_ps(pool.ceiling()), _CMP_LE_OQ);
        if (!selected)
            return;
        alignas(64) float buffer[16];
        _mm512_store_ps(buffer, scores);
        while (selected) {
            const int lane = __builtin_ctz(selected);
            selected &= selected - 1;
            pool.add(buffer[lane], ids[start + lane]);
        }
    }

  public:
    CandidateReservoir<Capacity, true> pool;
    explicit Collector(int count) : pool(count) {}
    void set(const idx_t* new_ids, int n, const float* new_norm, float a, float b, float tail) {
        ids = new_ids;
        rows = n;
        norm = new_norm;
        inverse = _mm512_set1_ps(1.f / a);
        base = _mm512_set1_ps(b + .5f * tail);
    }
    void set_block_origin(size_t, size_t j) override { offset = j; }
    void handle(size_t, size_t block, faiss::simd16uint16 a, faiss::simd16uint16 b) override {
        const int start = offset + 32 * block;
        scores(start, a.i);
        if (start + 16 < rows)
            scores(start + 16, b.i);
    }
};

template <int D> class Search {
    MatrixFile<float> centers;
    std::shared_ptr<Native> primary;
    Coarse coarse;
    std::optional<Bank> bank;
    std::optional<ShortLut<side_bytes * 2>> codebook;
    const int layout = faiss::pq4_preferred_qbs(1);

    template <int Capacity>
    int shortlist(const float* query, const Point& p, const idx_t* ids, const float* distances,
                  Measured& measured, Hit* candidates, Result& result) const {
        Collector<Capacity> collector(p.verify);
        const auto& side = *bank;
        const auto t = now();
        std::array<float, side_dimension> projected, residual;
        project<D>(query, side.project.data(), centers.columns, side_dimension, projected.data());
        result.project_ns = now() - t;
        Lookup<side_bytes * 2> lut;
        for (int i = 0; i < p.side; ++i) {
            const auto j = ids[i];
            const auto n = side.rows(j);
            if (!n)
                continue;
            const auto a = now();
            for (int k = 0; k < side_dimension; ++k)
                residual[k] = projected[k] - side.centers[j][k];
            const float tail = std::max(
                0.f, distances[i] - faiss::fvec_norm_L2sqr(residual.data(), side_dimension));
            codebook->table_exact(residual.data(), lut.raw.data());
            lut.pack_simd(layout);
            collector.set(side.id(j), n, side.norm(j), lut.scale, lut.base, tail);
            const auto b = now();
            result.side_lut_ns += b - a;
            faiss::pq4_accumulate_loop_qbs(layout, n, 2 * side_bytes, side.code(j),
                                           lut.packed.data(), collector, nullptr);
            result.side_scan_ns += now() - b;
            result.side_slots += side.sizes[j];
        }
        const auto start = now();
        const auto n = collector.pool.finish();
        for (int i = 0; i < n; ++i) {
            const auto id = static_cast<Id>(candidate_id(collector.pool.data()[i]));
            check(measured.add(id), "duplicate side candidate");
            candidates[i] = {id, score(*primary, query, id)};
        }
        std::partial_sort(
            candidates, candidates + std::min(n, k), candidates + n,
            [](auto a, auto b) { return a.score == b.score ? a.id < b.id : a.score < b.score; });
        result.side_exact = n;
        result.side_exact_ns = now() - start;
        return n;
    }

  public:
    Search(const fs::path& index, int count, int lists, size_t cap, const float* sample,
           bool use_side)
        : centers(index / "centroids.fbin"), primary(load((index / "index-32.rabitq").c_str(),
                                                          use_side, centers.columns, count, lists)),
          coarse((index / "index-32.rabitq").c_str(), centers.data(), centers.columns, lists, count,
                 primary.get(), sample) {
        if (use_side) {
            bank.emplace(index / "bank48", primary_owners(*primary), lists, cap);
            check(bank->project.columns == centers.columns, "invalid side projection dimensions");
            codebook.emplace(bank->book.data());
        }
    }

    Result query(const float* q, const Point& p) const {
        Result r;
        const auto start = now();
        alignas(64) std::array<float, D> fixed_rotation;
        std::vector<float, rabitqlib::memory::AlignedAllocator<float, 64, true>> generic_rotation;
        float* rotated = fixed_rotation.data();
        if constexpr (D == 0) {
            generic_rotation.resize(coarse.rotated_dimension());
            rotated = generic_rotation.data();
        }
        std::array<idx_t, local_route_width> local_lists;
        std::array<float, local_route_width> local_distances;
        std::vector<idx_t> extended_lists;
        std::vector<float> extended_distances;
        auto* lists = local_lists.data();
        auto* distances = local_distances.data();
        const int width = std::max(p.main, p.side);
        if (width > local_route_width) {
            extended_lists.resize(width);
            extended_distances.resize(width);
            lists = extended_lists.data();
            distances = extended_distances.data();
        }
        coarse.rotate(q, rotated);
        r.route.rotation = now() - start;
        r.rc = coarse.budget(width, p.rc_base);
        coarse.rank(q, rotated, width, p.rc_base, lists, distances, r.route);
        r.coarse_ns = now() - start;
        Measured measured(p.verify + k);
        std::array<Hit, side_budget_limit> candidates;
        int n = 0;
        if (p.side > 0) {
            n = p.verify <= 100
                    ? shortlist<100>(q, p, lists, distances, measured, candidates.data(), r)
                    : shortlist<200>(q, p, lists, distances, measured, candidates.data(), r);
        }
        const int seeded = std::min(n, k);
        if (p.main == 0) {
            std::copy_n(candidates.begin(), seeded, r.top.begin());
            r.found = seeded;
        } else {
            const auto primary_result =
                scan_prepared(*primary, q, rotated, lists, p.main, candidates.data(), seeded,
                              p.side ? &measured : nullptr, r.top.data());
            r.main_exact = primary_result.exact;
            r.main_slots = primary_result.slots;
            r.repeat = primary_result.duplicates;
            r.main_scan_ns = primary_result.scan;
            r.main_lut_ns = primary_result.setup;
            r.found = primary_result.found;
        }
        r.total_ns = now() - start;
        return r;
    }
};

template <int D>
void run(const fs::path& index, const MatrixFile<float>& queries, int count, int lists, size_t cap,
         const std::vector<Point>& points, std::ostream& out, int threads) {
    const bool use_side =
        std::any_of(points.begin(), points.end(), [](const Point& p) { return p.side > 0; });
    Search<D> engine(index, count, lists, cap, queries[0], use_side);
    out << "point\tquery\trc\tmain_slots\tside_slots\tmain_fp32\tside_fp32\tskip_duplicate\twall_ns"
           "\tcoarse_ns\tprojection_ns\tside_lut_ns\tside_scan_ns\tside_exact_ns\tmain_lut_"
           "ns\tmain_scan_ns\tids\n";
    std::vector<Result> results(queries.rows);
    for (const auto& point : points) {
        for (int j = 0; j < std::min(50, queries.rows); ++j)
            engine.query(queries[j], point);
        std::exception_ptr failure;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int j = 0; j < queries.rows; ++j) {
            try {
                results[j] = engine.query(queries[j], point);
            } catch (...) {
#pragma omp critical(hullscout_exception)
                if (!failure)
                    failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
        for (int j = 0; j < queries.rows; ++j) {
            const auto& r = results[j];
            out << point.name << '\t' << j << '\t' << r.rc << '\t' << r.main_slots << '\t'
                << r.side_slots << '\t' << r.main_exact << '\t' << r.side_exact << '\t' << r.repeat
                << '\t' << r.total_ns << '\t' << r.coarse_ns << '\t' << r.project_ns << '\t'
                << r.side_lut_ns << '\t' << r.side_scan_ns << '\t' << r.side_exact_ns << '\t'
                << r.main_lut_ns << '\t' << r.main_scan_ns << '\t';
            for (int k = 0; k < r.found; ++k) {
                if (k)
                    out << ',';
                out << r.top[k].id;
            }
            out << '\n';
        }
        out.flush();
    }
}
} // namespace hullscout

int main(int argc, char** argv) {
    using namespace hullscout;
    try {
        if (argc != 9)
            throw std::invalid_argument("usage: hullscout-kN INDEX QUERY.fbin COUNT LISTS SIDE_CAP "
                                        "MENU.tsv OUTPUT.tsv THREADS");
        omp_set_num_threads(1);
        const fs::path index = argv[1];
        const MatrixFile<float> query(argv[2]);
        const MatrixFile<float> centers(index / "centroids.fbin");
        const int count = std::stoi(argv[3]), lists = std::stoi(argv[4]),
                  threads = std::stoi(argv[8]);
        const auto cap = std::stoull(argv[5]);
        check(query.rows > 0 && query.columns == centers.columns && lists == centers.rows &&
                  lists % 32 == 0 && lists >= 32 && count > 0 && threads > 0,
              "invalid index or query shape");
        std::ifstream menu(argv[6]);
        std::ofstream out(argv[7]);
        check(menu.good() && out.good(), "unable to open menu or output");
        std::vector<Point> points;
        for (Point p; menu >> p.name;) {
            check(bool(menu >> p.main >> p.side >> p.verify >> p.rc_base), "malformed menu");
            check(p.main >= 0 && p.main <= lists && p.side >= 0 && p.side <= lists &&
                      (p.main > 0 || p.side > 0) &&
                      (p.side == 0 ? p.verify == 0
                                   : cap > 0 && p.verify > 0 && p.verify <= side_budget_limit) &&
                      p.rc_base > 0 && p.rc_base <= lists,
                  "invalid search point");
            points.push_back(p);
        }
        check(!points.empty(), "empty menu");
        switch (query.columns) {
        case 960:
            run<960>(index, query, count, lists, cap, points, out, threads);
            break;
        case 1536:
            run<1536>(index, query, count, lists, cap, points, out, threads);
            break;
        case 3072:
            run<3072>(index, query, count, lists, cap, points, out, threads);
            break;
        case 4096:
            run<4096>(index, query, count, lists, cap, points, out, threads);
            break;
        default:
            run<0>(index, query, count, lists, cap, points, out, threads);
            break;
        }
        check(bool(out), "error writing output");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
