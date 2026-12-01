#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include <cstddef>

namespace rabitqlib {
template <typename T> class Rotator;
namespace ivf {
class IVF;
}
} // namespace rabitqlib

namespace hullscout {
using Id = std::uint32_t;
constexpr Id missing = UINT32_MAX;
#ifndef HULLSCOUT_K
#define HULLSCOUT_K 10
#endif
constexpr int k = HULLSCOUT_K;

struct Hit {
    Id id;
    float score;
};

struct Measured {
    std::array<Id, 512> table;
    uint32_t mask;
    explicit Measured(int maximum) : mask(maximum <= 112 ? 127 : 511) {
        std::fill_n(table.begin(), mask + 1, missing);
    }
    uint32_t position(Id id) const {
        const auto hash = id * 2654435761u;
        return (mask == 127 ? hash >> 25 : hash >> 23);
    }
    bool add(Id id) {
        auto i = position(id);
        while (table[i] != missing && table[i] != id)
            i = (i + 1) & mask;
        if (table[i] == id)
            return false;
        table[i] = id;
        return true;
    }
    bool contains(Id id) const {
        auto i = position(id);
        while (table[i] != missing && table[i] != id)
            i = (i + 1) & mask;
        return table[i] == id;
    }
};

struct Stats {
    int slots = 0, duplicates = 0, exact = 0, found = 0;
    std::int64_t setup = 0, scan = 0;
};

struct Context {
    const Measured* measured;
    Stats* stat;
};
extern thread_local const Context* context;

struct Native;
std::shared_ptr<Native> load(const char* path, bool prepare_lookup, std::size_t dim,
                             std::size_t count, std::size_t clusters);
float score(const Native&, const float* q, Id id);
void rotate_query(const Native&, const float* query, float* output);
const float* rotated_centroid(const Native&, Id);
Stats scan_prepared(const Native&, const float*, const float*, const std::int64_t*, int, const Hit*,
                    int, const Measured*, Hit*);
std::vector<int> primary_owners(const Native&);
void install_rotation(rabitqlib::ivf::IVF&, std::unique_ptr<rabitqlib::Rotator<float>>);
} // namespace hullscout
