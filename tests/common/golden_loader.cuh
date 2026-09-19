#ifndef MODELS_GOLDEN_LOADER_CUH
#define MODELS_GOLDEN_LOADER_CUH

// ====================================================================
// golden_loader.cuh — host-side reader for .tapidgold per-kernel golden cases.
//
// Lets a CUDA unit test do this, with no Python, no checkpoint, no pipeline:
//
//   GoldenCase c = LoadGoldenCase("tests/golden/tiny/rmsnorm.tapidgold");
//   const GoldenTensor& x   = c.at("x");
//   const GoldenTensor& w   = c.at("weight");
//   const GoldenTensor& exp = c.at("expected");
//   ... upload, run the WorkerOP body, download ...
//   GoldenDiff d = CompareToGolden(got.data(), exp);
//   if (!d.Passes(1e-4f, 1e-4f)) { printf("%s\n", d.Describe().c_str()); fail(); }
//
// Format is documented in python/tapid/phase5b/golden.py. Host-only, header-
// only, no CUDA calls — usable from a plain C++ TU too.
// ====================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace tapid_golden {

enum class GoldenDType : uint32_t { F32 = 0, I32 = 1, I64 = 2 };

struct GoldenTensor {
    std::string           name;
    GoldenDType           dtype = GoldenDType::F32;
    std::vector<uint64_t> dims;
    std::vector<uint8_t>  bytes;

    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return dims.empty() ? 1u : n;
    }
    uint64_t rows() const { return dims.size() >= 1 ? dims[0] : 1u; }
    uint64_t cols() const { return dims.size() >= 2 ? dims[1] : 1u; }

    const float*   f32() const { return reinterpret_cast<const float*>(bytes.data()); }
    const int32_t* i32() const { return reinterpret_cast<const int32_t*>(bytes.data()); }

    // Scalars are stored as 0-d or 1-element tensors (eps, rotary_dim, ...).
    float   scalar_f32() const { return f32()[0]; }
    int32_t scalar_i32() const { return i32()[0]; }
};

struct GoldenCase {
    std::string                         path;
    std::map<std::string, GoldenTensor> tensors;

    bool has(const std::string& name) const { return tensors.count(name) != 0; }

    // Missing tensor is a hard error: a test that silently skips a comparison
    // is worse than one that fails.
    const GoldenTensor& at(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            std::fprintf(stderr,
                         "[golden] %s: no tensor named '%s'. Present:", path.c_str(),
                         name.c_str());
            for (const auto& kv : tensors) std::fprintf(stderr, " %s", kv.first.c_str());
            std::fprintf(stderr, "\n");
            std::abort();
        }
        return it->second;
    }
};

namespace detail {

template <typename T>
inline bool ReadPod(std::ifstream& fh, T* out) {
    fh.read(reinterpret_cast<char*>(out), sizeof(T));
    return static_cast<bool>(fh);
}

}  // namespace detail

// Returns an empty case (tensors.empty()) on any failure, after printing why.
inline GoldenCase LoadGoldenCase(const std::string& path) {
    GoldenCase out;
    out.path = path;

    std::ifstream fh(path, std::ios::binary);
    if (!fh) {
        std::fprintf(stderr, "[golden] cannot open %s\n", path.c_str());
        return out;
    }

    char magic[4] = {};
    fh.read(magic, 4);
    if (!fh || std::memcmp(magic, "TPGD", 4) != 0) {
        std::fprintf(stderr, "[golden] %s: bad magic (not a .tapidgold file)\n", path.c_str());
        return out;
    }

    uint32_t version = 0, n_tensors = 0;
    if (!detail::ReadPod(fh, &version) || !detail::ReadPod(fh, &n_tensors)) return out;
    if (version != 1u) {
        std::fprintf(stderr, "[golden] %s: version %u, expected 1\n", path.c_str(), version);
        return out;
    }

    for (uint32_t i = 0; i < n_tensors; i++) {
        uint32_t name_len = 0;
        if (!detail::ReadPod(fh, &name_len)) return out;
        std::string name(name_len, '\0');
        fh.read(name.data(), name_len);

        GoldenTensor t;
        t.name = name;
        uint32_t dtype_code = 0, ndim = 0;
        if (!detail::ReadPod(fh, &dtype_code) || !detail::ReadPod(fh, &ndim)) return out;
        t.dtype = static_cast<GoldenDType>(dtype_code);
        t.dims.resize(ndim);
        for (uint32_t d = 0; d < ndim; d++) {
            if (!detail::ReadPod(fh, &t.dims[d])) return out;
        }
        uint64_t nbytes = 0;
        if (!detail::ReadPod(fh, &nbytes)) return out;
        t.bytes.resize(static_cast<size_t>(nbytes));
        fh.read(reinterpret_cast<char*>(t.bytes.data()), static_cast<std::streamsize>(nbytes));
        if (!fh) {
            std::fprintf(stderr, "[golden] %s: truncated tensor '%s'\n", path.c_str(),
                         name.c_str());
            return out;
        }
        out.tensors.emplace(name, std::move(t));
    }
    return out;
}

// ---------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------

struct GoldenDiff {
    bool     shape_ok      = true;
    uint64_t n_compared    = 0;
    uint64_t first_bad_idx = 0;
    double   max_abs       = 0.0;
    double   max_rel       = 0.0;
    double   got_at_worst  = 0.0;
    double   want_at_worst = 0.0;
    uint64_t n_nonfinite   = 0;

    bool Passes(float atol, float rtol) const {
        if (!shape_ok || n_nonfinite != 0) return false;
        return max_abs <= atol + rtol * std::fabs(want_at_worst);
    }

    std::string Describe() const {
        char buf[512];
        if (!shape_ok) {
            std::snprintf(buf, sizeof(buf), "[golden] SHAPE MISMATCH (%llu elements compared)",
                          (unsigned long long)n_compared);
            return buf;
        }
        std::snprintf(buf, sizeof(buf),
                      "[golden] max_abs=%.6e max_rel=%.6e at idx %llu "
                      "(got %.9g, want %.9g); nonfinite=%llu of %llu",
                      max_abs, max_rel, (unsigned long long)first_bad_idx, got_at_worst,
                      want_at_worst, (unsigned long long)n_nonfinite,
                      (unsigned long long)n_compared);
        return buf;
    }
};

// `got` must hold at least expected.numel() floats, densely packed. If the
// kernel wrote at a padded stride, repack before calling — a stride mismatch
// here would be reported as a value error and waste an afternoon.
inline GoldenDiff CompareToGolden(const float* got, const GoldenTensor& expected) {
    GoldenDiff d;
    if (got == nullptr || expected.dtype != GoldenDType::F32) {
        d.shape_ok = false;
        return d;
    }
    const float* want = expected.f32();
    const uint64_t n = expected.numel();
    d.n_compared = n;

    for (uint64_t i = 0; i < n; i++) {
        const double g = static_cast<double>(got[i]);
        const double w = static_cast<double>(want[i]);
        if (!std::isfinite(g)) {
            d.n_nonfinite++;
            continue;
        }
        const double abs_diff = std::fabs(g - w);
        if (abs_diff > d.max_abs) {
            d.max_abs = abs_diff;
            d.max_rel = abs_diff / (std::fabs(w) > 1e-12 ? std::fabs(w) : 1e-12);
            d.first_bad_idx = i;
            d.got_at_worst = g;
            d.want_at_worst = w;
        }
    }
    return d;
}

}  // namespace tapid_golden

#endif  // MODELS_GOLDEN_LOADER_CUH
