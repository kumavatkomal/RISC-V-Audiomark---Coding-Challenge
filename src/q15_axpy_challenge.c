// src/q15_axpy_challenge.c
// Single-solution RVV challenge: Q15 y = a + alpha * b  (saturating to Q15)
//

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// -------------------- Scalar reference (no intrinsics) --------------------
static inline int16_t sat_q15_scalar(int32_t v) {
    if (v >  32767) return  32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

void q15_axpy_ref(const int16_t *a, const int16_t *b,
                  int16_t *y, int n, int16_t alpha)
{
    for (int i = 0; i < n; ++i) {
        int32_t acc = (int32_t)a[i] + (int32_t)alpha * (int32_t)b[i];
        y[i] = sat_q15_scalar(acc);
    }
}

// -------------------- RVV include per ratified v1.0 spec ------------------
#if __riscv_v_intrinsic >= 1000000
  #include <riscv_vector.h>
#endif

// -------------------- RVV implementation (mentees edit only here) ---------
void q15_axpy_rvv(const int16_t *a, const int16_t *b,
                  int16_t *y, int n, int16_t alpha)
{
#if !defined(__riscv) || !defined(__riscv_vector) || (__riscv_v_intrinsic < 1000000)
    q15_axpy_ref(a, b, y, n, alpha);
#else
    // Guard against non-positive lengths (matches scalar reference behavior)
    if (n <= 0) return;

    size_t avl = (size_t)n;

    // VLA strip-mining loop: processes as many elements as the HW supports
    // per iteration, works for any VLEN.
    // LMUL=4 for int16 -> LMUL=8 for widened int32, maximizing throughput.
    while (avl > 0) {
        size_t vl = __riscv_vsetvl_e16m4(avl);

        // 1. Load source vectors a[i] and b[i] as Q15 (int16)
        vint16m4_t va = __riscv_vle16_v_i16m4(a, vl);
        vint16m4_t vb = __riscv_vle16_v_i16m4(b, vl);

        // 2. Widening multiply: alpha * b[i] -> int32
        //    vwmul sign-extends both operands to 32-bit before multiply,
        //    so the full product is exact (no overflow in int32).
        vint32m8_t prod = __riscv_vwmul_vx_i32m8(vb, alpha, vl);

        // 3. Widening add: acc = (int32)a[i] + alpha*b[i]
        //    vwadd.wv adds a single-width (16-bit) vector to a double-width
        //    (32-bit) vector, sign-extending a[i] before the add.
        vint32m8_t acc = __riscv_vwadd_wv_i32m8(prod, va, vl);

        // 4. Narrowing clip with saturation: int32 -> int16
        //    vnclip computes sat_q15(acc >> 0) = sat_q15(acc).
        //    Shift amount = 0, rounding mode irrelevant (no fractional bits).
        vint16m4_t vy = __riscv_vnclip_wx_i16m4(acc, 0, __RISCV_VXRM_RNU, vl);

        // 5. Store result
        __riscv_vse16_v_i16m4(y, vy, vl);

        // Advance pointers
        a   += vl;
        b   += vl;
        y   += vl;
        avl -= vl;
    }
#endif
}

// -------------------- Verification & tiny benchmark -----------------------
static int verify_equal(const int16_t *ref, const int16_t *test, int n, int32_t *max_diff) {
    int ok = 1;
    int32_t md = 0;
    for (int i = 0; i < n; ++i) {
        int32_t d = (int32_t)ref[i] - (int32_t)test[i];
        if (d < 0) d = -d;
        if (d > md) md = d;
        if (d != 0) ok = 0;
    }
    *max_diff = md;
    return ok;
}

#if defined(__riscv)
static inline uint64_t rdcycle(void) { uint64_t c; asm volatile ("rdcycle %0" : "=r"(c)); return c; }
#endif

int main(void) {
    int ok = 1;
    const int N = 4096;
    int16_t *a  = (int16_t*)aligned_alloc(64, N * sizeof(int16_t));
    int16_t *b  = (int16_t*)aligned_alloc(64, N * sizeof(int16_t));
    int16_t *y0 = (int16_t*)aligned_alloc(64, N * sizeof(int16_t));
    int16_t *y1 = (int16_t*)aligned_alloc(64, N * sizeof(int16_t));

    srand(1234);
    for (int i = 0; i < N; ++i) {
        a[i] = (int16_t)((rand() % 65536) - 32768);
        b[i] = (int16_t)((rand() % 65536) - 32768);
    }

    const int16_t alpha = 3;

#if defined(__riscv)
    uint64_t c0, c1;

    c0 = rdcycle();
    q15_axpy_ref(a, b, y0, N, alpha);
    c1 = rdcycle();
    printf("Cycles ref: %llu\n", (unsigned long long)(c1 - c0));

    int32_t md = 0;

    c0 = rdcycle();
    q15_axpy_rvv(a, b, y1, N, alpha);
    c1 = rdcycle();
    ok = verify_equal(y0, y1, N, &md);
    printf("Verify RVV: %s (max diff = %d)\n", ok ? "OK" : "FAIL", (int)md);
    printf("Cycles RVV: %llu\n", (unsigned long long)(c1 - c0));
#else
    // Non-RISC-V host: just verify that RVV fallback matches ref
    q15_axpy_ref(a, b, y0, N, alpha);
    q15_axpy_rvv(a, b, y1, N, alpha);
    int32_t md = 0;
    ok = verify_equal(y0, y1, N, &md);
    printf("Verify (host fallback): %s (max diff = %d)\n", ok ? "OK" : "FAIL", (int)md);
#endif

    free(a); free(b); free(y0); free(y1);
    return ok ? 0 : 1;
}
