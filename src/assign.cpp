#include "hull_simplex.h"
#include "matrix_file.h"

#include <faiss/IndexFlat.h>
#include <omp.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace hullscout {
namespace fs = std::filesystem;
using faiss::idx_t;
using Clock = std::chrono::steady_clock;
constexpr int K = 16, C = copies, batch = 8192;
using AssignmentSimplex = Simplex<K>;
constexpr double proximity = .15;

double elapsed(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

template <class T> struct MatrixOut {
    std::ofstream stream;
    MatrixOut(const fs::path& path, int n, int d) : stream(path, std::ios::binary) {
        const std::array<int32_t, 2> shape{n, d};
        stream.write(reinterpret_cast<const char*>(shape.data()), sizeof(shape));
    }
    void append(const T* data, int n) {
        stream.write(reinterpret_cast<const char*>(data), sizeof(T) * n);
        if (!stream)
            throw std::runtime_error("could not write assignment matrix");
    }
};

struct Sink {
    MatrixOut<int32_t> ids;
    MatrixOut<float> score, initial;
    std::vector<int32_t> target = std::vector<int32_t>(batch * C);
    std::vector<float> value = std::vector<float>(batch * C), base_gain = std::vector<float>(batch);
    std::array<int64_t, C + 1> hist{};
    int64_t fallback = 0, increases = 0;
    double seconds = 0;

    Sink(const fs::path& dir, int n)
        : ids(dir / "hull-dest.ibin", n, C), score(dir / "hull-score.fbin", n, C),
          initial(dir / "initial.fbin", n, 1) {}

    void add(const std::vector<AssignmentSimplex::Gram>& gram,
             const std::vector<std::array<int32_t, K>>& center, int count) {
        const auto t = Clock::now();
        int64_t bins[C + 1]{}, backup = 0, up = 0;
#pragma omp parallel for reduction(+ : backup, up, bins[ : C + 1])
        for (int i = 0; i < count; ++i) {
            const auto shifted = AssignmentSimplex::with_proximity(gram[i], proximity);
            const auto path = AssignmentSimplex::greedy(shifted, center[i].data());
            ++bins[path.count];
            backup += path.fallback;
            up += path.nonmonotone;
            base_gain[i] = shifted[0];
            for (int j = 0; j < C; ++j) {
                target[i * C + j] = j < path.count ? center[i][path.ids[j]] : -1;
                value[i * C + j] = path.gain[j];
            }
        }
        seconds += elapsed(t);
        for (int j = 0; j <= C; ++j)
            hist[j] += bins[j];
        fallback += backup;
        increases += up;
        ids.append(target.data(), count * C);
        score.append(value.data(), count * C);
        initial.append(base_gain.data(), count);
    }
};

} // namespace hullscout

int main(int argc, char** argv) {
    using namespace hullscout;
    try {
        if (argc != 4)
            throw std::runtime_error(
                "usage: hullscout-assign INDEX_DIR NEW_ASSIGNMENT_DIR THREADS");
        const fs::path root = argv[1], out = argv[2];
        omp_set_num_threads(std::stoi(argv[3]));
        const MatrixFile<float> base(root / "base.fbin");
        const MatrixFile<int32_t> pairs(root / "primary.ibin");
        const MatrixFile<float> original(root / "centroids.fbin");
        const int nlist = original.rows, d = base.columns;
        if (original.columns != d || pairs.rows != base.rows || pairs.columns != 1 || nlist < K)
            throw std::runtime_error("base, centroids and owners must share their geometry");
        if (!fs::create_directory(out))
            throw std::runtime_error("assignment directory already exists");
        const auto start = Clock::now();
        std::vector<float> centroids(original.data(), original.data() + size_t(nlist) * d);
        std::vector<float> distances(size_t(nlist) * nlist);
        faiss::IndexFlatL2 quantizer(d);
        quantizer.add(nlist, centroids.data());
#pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < nlist; ++i) {
            const float* a = centroids.data() + size_t(i) * d;
            for (int j = 0; j < i; ++j) {
                const float* b = centroids.data() + size_t(j) * d;
                double sum = 0;
#pragma omp simd reduction(+ : sum)
                for (int k = 0; k < d; ++k) {
                    const double diff = double(a[k]) - b[k];
                    sum += diff * diff;
                }
                distances[size_t(i) * nlist + j] = distances[size_t(j) * nlist + i] = float(sum);
            }
        }
        const double center_seconds = elapsed(start);
        Sink sink(out, base.rows);
        std::vector<float> near_dist(batch * K);
        std::vector<idx_t> near_id(batch * K);
        std::vector<AssignmentSimplex::Gram> gram(batch);
        std::vector<std::array<int32_t, K>> center(batch);
        double near_seconds = 0, gram_seconds = 0;
        int64_t swapped = 0;
        for (int at = 0; at < base.rows; at += batch) {
            const int n = std::min(batch, base.rows - at);
            auto t = Clock::now();
            quantizer.search(n, base[at], K, near_dist.data(), near_id.data());
            near_seconds += elapsed(t);
            t = Clock::now();
            int64_t missing = 0;
#pragma omp parallel for reduction(+ : swapped, missing)
            for (int i = 0; i < n; ++i) {
                auto* ids = near_id.data() + i * K;
                auto* dd = near_dist.data() + i * K;
                const auto owner = std::find(ids, ids + K, pairs[at + i][0]);
                if (owner == ids + K) {
                    ++missing;
                    continue;
                }
                if (owner != ids) {
                    ++swapped;
                    std::swap(dd[0], dd[owner - ids]);
                    std::swap(ids[0], *owner);
                }
                std::copy_n(ids, K, center[i].data());
                auto& g = gram[i];
                for (int u = 0; u < K; ++u) {
                    g[u * K + u] = dd[u];
                    for (int v = 0; v < u; ++v)
                        g[u * K + v] = g[v * K + u] =
                            .5 * (double(dd[u]) + dd[v] - distances[ids[u] * nlist + ids[v]]);
                }
            }
            if (missing)
                throw std::runtime_error("candidate pool does not contain a primary ID");
            gram_seconds += elapsed(t);
            sink.add(gram, center, n);
            if ((at / batch) % 64 == 0)
                std::cout << "rows " << at + n << " near_s " << near_seconds << " gram_s "
                          << gram_seconds << std::endl;
        }
        std::ofstream p(out / "assignments.json");
        p << "{\"rows\":" << base.rows << ",\"dimension\":" << d << ",\"lists\":" << nlist
          << ",\"candidates\":" << K << ",\"max_copies\":" << C << ",\"proximity\":" << proximity
          << ",\"centroid_cache_s\":" << center_seconds << ",\"nearest_s\":" << near_seconds
          << ",\"gram_s\":" << gram_seconds << ",\"full_s\":" << elapsed(start)
          << ",\"owner_swapped\":" << swapped << ",\"score_s\":" << sink.seconds
          << ",\"fallback\":" << sink.fallback << ",\"nonmonotone_steps\":" << sink.increases
          << ",\"copies_hist\":[";
        int64_t positive = 0;
        for (int k = 0; k <= C; ++k) {
            p << (k ? "," : "") << sink.hist[k];
            positive += k * sink.hist[k];
        }
        p << "],\"positive_edges\":" << positive << "}\n";
        if (!p)
            throw std::runtime_error("could not write assignment summary");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
