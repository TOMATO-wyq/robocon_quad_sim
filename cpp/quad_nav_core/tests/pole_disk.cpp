// Shared offline geometry audit from the 04b89f5 review kit (measure.cpp).
// Offline audit. Geometry is supplied by MuJoCo in mesh-local coordinates.
// Frame: X along the pole line, Y outward (desired side), Z above pole top.
// For each pose test actual projected triangles clipped at Z=0 against R=50 mm.
// Also find the smallest translation along +Y putting this mesh entirely past
// the far side of the circle in every X slice with |X| <= R and Z >= 0.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <numeric>
#include <vector>

using std::abs;
using std::max;
using std::min;

namespace {

constexpr double R = 0.05;

struct V {
    double x, y, z;
    V operator+(V p) const { return {x + p.x, y + p.y, z + p.z}; }
    V operator-(V p) const { return {x - p.x, y - p.y, z - p.z}; }
    V operator*(double s) const { return {x * s, y * s, z * s}; }
    double dim(int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    double d2() const { return x * x + y * y; }
};

struct AABB {
    V c, h;
    int first, last, left, right;
};

struct Frame {
    V o, x, y, z;
    V operator()(V a) const { return o + x * a.x + y * a.y + z * a.z; }
    V box(V a) const {
        return {abs(x.x) * a.x + abs(y.x) * a.y + abs(z.x) * a.z,
                abs(x.y) * a.x + abs(y.y) * a.y + abs(z.y) * a.z,
                abs(x.z) * a.x + abs(y.z) * a.y + abs(z.z) * a.z};
    }
};

struct Result {
    double d2 = 0.0225;
    double delta = -1.e8;
    V nearest{};
    V maxpoint{};
};

struct Mesh {
    std::vector<V> v, ctr;
    std::vector<int> f, perm;
    std::vector<AABB> boxes;

    Mesh(int nv, int nf, const float* vert, const int* face)
        : v(nv), ctr(nf), f(face, face + 3 * nf), perm(nf) {
        for (int i = 0; i < nv; ++i) {
            v[i] = {vert[3 * i], vert[3 * i + 1], vert[3 * i + 2]};
        }
        for (int i = 0; i < nf; ++i) {
            ctr[i] = (v[f[3 * i]] + v[f[3 * i + 1]] + v[f[3 * i + 2]]) * (1.0 / 3.0);
        }
        std::iota(perm.begin(), perm.end(), 0);
        make(0, nf);
    }

    int make(int l, int r) {
        V lo{1e9, 1e9, 1e9}, hi{-1e9, -1e9, -1e9};
        for (int i = l; i < r; ++i) {
            for (int k = 0; k < 3; ++k) {
                V p = v[f[perm[i] * 3 + k]];
                lo = {min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z)};
                hi = {max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z)};
            }
        }
        int n = static_cast<int>(boxes.size());
        V h = (hi - lo) * 0.5;
        boxes.push_back({(hi + lo) * 0.5, h, l, r, -1, -1});
        if (r - l > 12) {
            int a = h.x > h.y ? 0 : 1;
            if (h.z > h.dim(a)) a = 2;
            int mid = (l + r) / 2;
            std::nth_element(
                perm.begin() + l, perm.begin() + mid, perm.begin() + r,
                [&](int i, int j) { return ctr[i].dim(a) < ctr[j].dim(a); });
            int left = make(l, mid);
            int right = make(mid, r);
            boxes[n].left = left;
            boxes[n].right = right;
        }
        return n;
    }

    static inline void lateral(V p, Result& r) {
        if (abs(p.x) > R + 1e-12) return;
        double a = std::sqrt(max(0.0, R * R - p.x * p.x)) - p.y;
        if (a > r.delta) {
            r.delta = a;
            r.maxpoint = p;
        }
    }

    static inline void edge(V p, V q, Result& r, bool shift) {
        V u = q - p;
        if (!shift) {
            double t = u.d2() == 0.0 ? 0.0 : std::clamp(-(p.x * u.x + p.y * u.y) / u.d2(), 0.0, 1.0);
            V w = p + u * t;
            if (w.d2() < r.d2) {
                r.d2 = w.d2();
                r.nearest = w;
            }
            return;
        }
        if (p.x > q.x) {
            std::swap(p, q);
            u = q - p;
        }
        if (p.x > R || q.x < -R) return;
        if (u.x <= 1e-15) {
            lateral(p.y < q.y ? p : q, r);
            return;
        }
        // Maximum of sqrt(R^2-X^2)-Y(X) on this segment.
        double x = std::clamp(-R * u.y / std::sqrt(u.d2()), p.x, q.x);
        lateral(p + u * ((x - p.x) / u.x), r);
    }

    inline void triangle(int id, const Frame& t, Result& r, bool shift) const {
        V w[3];
        for (int k = 0; k < 3; ++k) w[k] = t(v[f[id * 3 + k]]);
        V p[4];
        int n = 0;
        for (int k = 0; k < 3; ++k) {
            V a = w[k], b = w[(k + 1) % 3];
            if (a.z >= 0.0) p[n++] = a;
            if ((a.z < 0.0 && b.z > 0.0) || (a.z > 0.0 && b.z < 0.0)) {
                p[n++] = a + (b - a) * (a.z / (a.z - b.z));
            }
        }
        bool pos = false, neg = false;
        for (int j = 0; j < n; ++j) {
            V a = p[j], b = p[(j + 1) % n];
            double cross = a.x * b.y - a.y * b.x;
            if (cross > 0.0) pos = true;
            if (cross < 0.0) neg = true;
            edge(a, b, r, shift);
        }
        if (!shift && n >= 3 && (pos != neg)) {
            r.d2 = 0.0;
            r.nearest = {0.0, 0.0, 0.0};
        }
    }

    void visit(int i, const Frame& t, Result& r, bool shift) const {
        const auto& b = boxes[i];
        V c = t(b.c), h = t.box(b.h);
        double x = max(abs(c.x) - h.x, 0.0);
        if (c.z + h.z < -1e-10 || x > (shift ? R : 0.15) + 1e-10) return;
        if (shift) {
            if (std::sqrt(max(0.0, R * R - x * x)) - (c.y - h.y) < r.delta - 1e-10) return;
        } else {
            double y = max(abs(c.y) - h.y, 0.0);
            if (r.d2 == 0.0 || x * x + y * y > r.d2 + 1e-12) return;
        }
        if (b.left < 0) {
            for (int j = b.first; j < b.last; ++j) {
                triangle(perm[j], t, r, shift);
                if (!shift && r.d2 == 0.0) return;
            }
        } else {
            visit(b.left, t, r, shift);
            visit(b.right, t, r, shift);
        }
    }
};

}  // namespace

extern "C" void probe_mesh(
    int nv,
    int nf,
    const float* vertices,
    const int* faces,
    int nt,
    const double* poses,
    double* out) {
    Mesh mesh(nv, nf, vertices, faces);
    for (int i = 0; i < nt; ++i) {
        const double* p = poses + i * 12;
        Frame frame{{p[0], p[1], p[2]},
                    {p[3], p[6], p[9]},
                    {p[4], p[7], p[10]},
                    {p[5], p[8], p[11]}};
        Result a;
        mesh.visit(0, frame, a, false);
        if (a.d2 < R * R) mesh.visit(0, frame, a, true);
        V w = a.maxpoint;
        double* q = out + i * 8;
        q[0] = std::sqrt(a.d2) - R;
        q[1] = a.delta;
        q[2] = w.x;
        q[3] = w.y;
        q[4] = w.z;
        q[5] = a.nearest.x;
        q[6] = a.nearest.y;
        q[7] = a.nearest.z;
    }
}
