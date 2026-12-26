#pragma once

// Fused single-token gate+up row-pair kernel declarations.
//
// These symbols are defined by inference/experts/balance/fused_gu.inc, which is
// compiled into the existing AVX2 and AVX-VNNI x86 kernel translation units right
// after cpu_q4k_compute.inc.  They reuse that file's decode helpers and arithmetic
// order so every gate and up dot product is bit-identical to two separate
// q4k_products_* calls for the same row and activation.

#include <cstddef>
#include <cstdint>

namespace moe_turbo::balance {

// out_g[r * out_stride] = gate row r . act0
// out_u[r * out_stride] = up   row r . act0
// for r in [0, nr), gate/up rows contiguous at row_bytes stride, activation Q8_K.
// type is 12 (Q4_K) or 13 (Q5_K), n a positive multiple of 256 and
// row_bytes == (n / 256) * (type == 12 ? 144 : 176).  Column 0 only is written;
// other columns in [1, out_stride) are left untouched.
void fused_gu_avx2(int type, int n, int nr, float* out_g, float* out_u, int out_stride,
                   const uint8_t* gate, const uint8_t* up, size_t row_bytes, const void* act0) noexcept;
void fused_gu_avxvnni(int type, int n, int nr, float* out_g, float* out_u, int out_stride,
                      const uint8_t* gate, const uint8_t* up, size_t row_bytes, const void* act0) noexcept;

}  // namespace moe_turbo::balance
