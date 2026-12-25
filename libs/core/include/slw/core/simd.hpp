#pragma once

#include <cstdint>

#if defined(_M_X64) || defined(__x86_64__)
#define SLW_ARCH_X86_64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define SLW_ARCH_X86_64 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SLW_SIMD_TARGET(feat) __attribute__((target(feat)))
#else
#define SLW_SIMD_TARGET(feat)
#endif

namespace slw::simd {

struct CpuFeatures {
    bool ssse3 = false;
    bool sse42 = false;
    bool avx2 = false;
    bool f16c = false;
};

[[nodiscard]] inline const CpuFeatures& get_cpu_features() noexcept {
    static const CpuFeatures features = []() noexcept -> CpuFeatures {
        CpuFeatures f{};
#if SLW_ARCH_X86_64
        int regs[4] = { 0, 0, 0, 0 };
        auto cpuid = [](int leaf, int subleaf, int out[4]) noexcept {
#if defined(_MSC_VER)
            __cpuidex(out, leaf, subleaf);
#else
            __cpuid_count(static_cast<unsigned int>(leaf), static_cast<unsigned int>(subleaf), out[0], out[1], out[2],
                          out[3]);
#endif
        };

        cpuid(0, 0, regs);
        const int max_leaf = regs[0];
        if (max_leaf >= 1) {
            cpuid(1, 0, regs);
            const uint32_t ecx = static_cast<uint32_t>(regs[2]);
            f.ssse3 = (ecx & (1u << 9u)) != 0u;
            f.sse42 = (ecx & (1u << 20u)) != 0u;
            const bool osxsave = (ecx & (1u << 27u)) != 0u;
            const bool avx = (ecx & (1u << 28u)) != 0u;
            const bool f16c_bit = (ecx & (1u << 29u)) != 0u;

            bool os_avx_enabled = false;
            if (osxsave && avx) {
                uint64_t xcr0 = 0;
#if defined(_MSC_VER)
                xcr0 = _xgetbv(0);
#else
                uint32_t eax = 0, edx = 0;
                __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
                xcr0 = (static_cast<uint64_t>(edx) << 32u) | eax;
#endif
                // Bits 1 (XMM) and 2 (YMM) must both be enabled by OS
                os_avx_enabled = (xcr0 & 0x6ull) == 0x6ull;
            }

            if (os_avx_enabled) {
                f.f16c = f16c_bit;
                if (max_leaf >= 7) {
                    cpuid(7, 0, regs);
                    const uint32_t ebx7 = static_cast<uint32_t>(regs[1]);
                    f.avx2 = (ebx7 & (1u << 5u)) != 0u;
                }
            }
        }
#endif
        return f;
    }();
    return features;
}

} // namespace slw::simd
