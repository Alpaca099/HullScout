#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace hullscout {
constexpr int copies = 5;
using Mask = unsigned;

inline Mask bit(int v) { return 1u << v; }

template <int vertices> struct Simplex {
    using Gram = std::array<double, vertices * vertices>;
    using Weights = std::array<double, vertices>;

    static double at(const Gram& g, int a, int b) { return g[a * vertices + b]; }

    struct Projection {
        Weights w{};
        double value = 0;
        Mask support = 0;
    };

    static double inner(const Gram& g, const Projection& p, int v) {
        double result = 0;
        for (Mask mask = p.support; mask; mask &= mask - 1) {
            const int u = __builtin_ctz(mask);
            result += p.w[u] * at(g, u, v);
        }
        return result;
    }

    static double objective(const Gram& g, const Projection& p) {
        double result = 0;
        for (Mask mask = p.support; mask; mask &= mask - 1) {
            const int v = __builtin_ctz(mask);
            result += p.w[v] * inner(g, p, v);
        }
        return result;
    }

    // Solve the affine-subspace problem using residual differences from a face
    // anchor. A singular face is handled by a strictly lower-dimensional face.
    static bool affine(const Gram& g, Mask support, Weights& w) {
        std::array<int, copies + 1> active{};
        int n = 0;
        for (Mask s = support; s; s &= s - 1)
            active[n++] = __builtin_ctz(s);
        const int anchor = active[--n];
        const double c = at(g, anchor, anchor);
        double a[copies][copies + 1]{};
        for (int i = 0; i < n; ++i) {
            const int u = active[i];
            a[i][n] = c - at(g, u, anchor);
            for (int j = 0; j < n; ++j) {
                const int v = active[j];
                a[i][j] = at(g, u, v) - at(g, u, anchor) - at(g, anchor, v) + c;
            }
        }
        for (int i = 0; i < n; ++i) {
            int p = i;
            for (int j = i + 1; j < n; ++j)
                if (std::abs(a[j][i]) > std::abs(a[p][i]))
                    p = j;
            if (std::abs(a[p][i]) <= 1.e-13 * std::max(1., c))
                return false;
            if (p != i)
                for (int j = i; j <= n; ++j)
                    std::swap(a[p][j], a[i][j]);
            for (int j = i + 1; j < n; ++j) {
                const double q = a[j][i] / a[i][i];
                for (int k = i + 1; k <= n; ++k)
                    a[j][k] -= q * a[i][k];
            }
        }
        w.fill(0.);
        w[anchor] = 1.;
        for (int i = n - 1; i >= 0; --i) {
            double f = a[i][n];
            for (int j = i + 1; j < n; ++j)
                f -= a[i][j] * w[active[j]];
            const double value = f / a[i][i];
            w[active[i]] = value;
            w[anchor] -= value;
        }
        return true;
    }

    static void clean(Projection& p, Mask scope) {
        double sum = 0;
        p.support = 0;
        for (Mask s = scope; s; s &= s - 1) {
            const int v = __builtin_ctz(s);
            if (p.w[v] > 1.e-12) {
                p.support |= bit(v);
                sum += p.w[v];
            } else
                p.w[v] = 0.;
        }
        for (Mask s = p.support; s; s &= s - 1)
            p.w[__builtin_ctz(s)] /= sum;
    }

    static Projection enumerate(const Gram& g, Mask allowed) {
        Projection best;
        best.value = std::numeric_limits<double>::infinity();
        for (Mask face = allowed; face; face = (face - 1) & allowed) {
            Projection p;
            if (!affine(g, face, p.w))
                continue;
            bool feasible = true;
            for (Mask s = face; s; s &= s - 1)
                feasible &= p.w[__builtin_ctz(s)] >= -1.e-11;
            if (!feasible)
                continue;
            clean(p, face);
            p.value = objective(g, p);
            if (p.value < best.value)
                best = p;
        }
        return best;
    }

    static Projection project(const Gram& g, Mask allowed, Projection current, int add,
                              int& fallback) {
        Mask face = current.support | bit(add);
        for (int iter = 0; iter < 64; ++iter) {
            Projection target;
            if (!affine(g, face, target.w))
                break;
            double step = 1.;
            for (Mask s = face; s; s &= s - 1) {
                const int v = __builtin_ctz(s);
                if (target.w[v] < -1.e-11)
                    step = std::min(step, current.w[v] / (current.w[v] - target.w[v]));
            }
            if (step < 1.) {
                for (Mask s = face; s; s &= s - 1) {
                    const int v = __builtin_ctz(s);
                    current.w[v] += (target.w[v] - current.w[v]) * step;
                }
                clean(current, face);
                face = current.support;
                continue;
            }
            clean(target, face);
            target.value = objective(g, target);
            double best = target.value - 1.e-11 * std::max(1., at(g, 0, 0));
            int enter = -1;
            for (Mask s = allowed & ~target.support; s; s &= s - 1) {
                const int u = __builtin_ctz(s);
                const double price = inner(g, target, u);
                if (price < best) {
                    best = price;
                    enter = u;
                }
            }
            if (enter < 0)
                return target;
            current = target;
            face = target.support | bit(enter);
        }
        ++fallback;
        return enumerate(g, allowed);
    }

    struct Path {
        std::array<int, copies> ids{};
        std::array<double, copies> gain{};
        int count = 0, fallback = 0, nonmonotone = 0;
    };

    static Path greedy(const Gram& g, const int32_t* ids) {
        Path out;
        out.ids.fill(-1);
        Mask used = 1;
        Projection current;
        current.support = 1;
        current.w[0] = 1.;
        current.value = at(g, 0, 0);
        const double tol = 1.e-10 * std::max(1., current.value);
        for (int i = 0; i < copies; ++i) {
            int best = -1;
            Projection winner = current;
            for (int v = 1; v < vertices; ++v) {
                if (used & bit(v))
                    continue;
                if (current.value - inner(g, current, v) <= tol)
                    continue;
                const Projection p = project(g, used | bit(v), current, v, out.fallback);
                if (p.value < winner.value - tol ||
                    (best >= 0 && std::abs(p.value - winner.value) <= tol && ids[v] < ids[best])) {
                    winner = p;
                    best = v;
                }
            }
            if (best < 0)
                break;
            out.ids[i] = best;
            out.gain[i] = current.value - winner.value;
            if (i && out.gain[i] > out.gain[i - 1] + tol)
                ++out.nonmonotone;
            ++out.count;
            used |= bit(best);
            current = winner;
        }
        return out;
    }

    // On the simplex this quadratic equals w'Mw + gamma * diag(M)'w.
    // Its gradient includes the linear term at inactive vertices as well.
    static Gram with_proximity(const Gram& g, double gamma) {
        Gram shifted = g;
        if (gamma == 0.)
            return shifted;
        const double half = .5 * gamma;
        for (int a = 0; a < vertices; ++a)
            for (int b = 0; b < vertices; ++b)
                shifted[a * vertices + b] += half * (at(g, a, a) + at(g, b, b));
        return shifted;
    }
};

} // namespace hullscout
