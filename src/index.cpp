#include "warm_ntu.hpp"
#include "coarse.hpp"
#include "matrix_file.h"
#include "rabitqlib/index/ivf/ivf.hpp"
#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <omp.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>

namespace hullscout {
namespace fs = std::filesystem;

template <class T> void matrix(const fs::path& file, const T* data, int rows, int d) {
    static_assert(sizeof(T) == 4);
    std::ofstream output(file, std::ios::binary);
    const int32_t shape[]{rows, d};
    output.write(reinterpret_cast<const char*>(shape), sizeof(shape));
    output.write(reinterpret_cast<const char*>(data), sizeof(T) * size_t(rows) * d);
    if (!output)
        throw std::runtime_error("could not write matrix");
}
void train(const fs::path& root, const fs::path& training, int nlist, int seed, int threads) {
    const MatrixFile<float> base(root / "base.fbin"), learn(training);
    if (base.columns != learn.columns || nlist < 32 || nlist > learn.rows || nlist % 32 ||
        threads < 1)
        throw std::runtime_error("partition needs positive threads and a multiple of 32 lists, "
                                 "with at least one training vector per centroid");
    if (fs::exists(root / "centroids.fbin") || fs::exists(root / "primary.ibin"))
        throw std::runtime_error("partition already exists");
    omp_set_num_threads(threads);
    faiss::ClusteringParameters cp;
    cp.seed = seed;
    faiss::Clustering clustering(base.columns, nlist, cp);
    faiss::IndexFlatL2 quantizer(base.columns);
    clustering.train(learn.rows, learn.data(), quantizer);
    matrix(root / "centroids.fbin", clustering.centroids.data(), nlist, base.columns);
    std::vector<int32_t> owners(base.rows);
    constexpr int batch = 8192;
    std::vector<float> scratch(batch);
    std::vector<faiss::idx_t> ids(batch);
    for (int offset = 0; offset < base.rows; offset += batch) {
        const int count = std::min(batch, base.rows - offset);
        quantizer.search(count, base[offset], 1, scratch.data(), ids.data());
        for (int j = 0; j < count; ++j)
            owners[offset + j] = ids[j];
    }
    matrix(root / "primary.ibin", owners.data(), base.rows, 1);
}

void build(const fs::path& data, const fs::path& out, int threads, const char* rotation) {
    const MatrixFile<float> base(data / "base.fbin"), centers(data / "centroids.fbin");
    const MatrixFile<int32_t> primary(data / "primary.ibin");
    if (base.columns != centers.columns || primary.rows != base.rows || primary.columns != 1)
        throw std::runtime_error("vector/partition mismatch");
    std::vector<rabitqlib::PID> owners(base.rows);
    for (int i = 0; i < base.rows; ++i) {
        const int owner = primary[i][0];
        if (owner < 0 || owner >= centers.rows)
            throw std::runtime_error("invalid owner");
        owners[i] = owner;
    }
    if (fs::exists(out))
        throw std::runtime_error("primary already exists");
    rabitqlib::ivf::IVF index(base.rows, base.columns, centers.rows, 32, rabitqlib::METRIC_L2,
                              base.columns < 64 ? rabitqlib::RotatorType::MatrixRotator
                                                : rabitqlib::RotatorType::FhtKacRotator,
                              rabitqlib::ivf::InitializerType::Flat);
    if (rotation)
        install_rotation(index, read_rotation(rotation, base.rows, base.columns, centers.rows));
    index.construct(base.data(), centers.data(), owners.data(), false, threads);
    const fs::path temporary = out.string() + ".part";
    index.save(temporary.c_str());
    fs::rename(temporary, out);
}

} // namespace hullscout

int main(int argc, char** argv) {
    using namespace hullscout;
    try {
        const std::string command = argc > 1 ? argv[1] : "";
        if (command == "partition" && argc == 7)
            train(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]), std::stoi(argv[6]));
        else if (command == "build" && (argc == 5 || argc == 6))
            build(argv[2], argv[3], std::stoi(argv[4]), argc == 6 ? argv[5] : nullptr);
        else
            throw std::invalid_argument("usage: hullscout-index {partition DIR LEARN.fbin LISTS "
                                        "SEED THREADS | build DIR OUTPUT THREADS [ROTATION.bin]}");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
