# Design Document: Q15 Saturating Multiply-Accumulate (RVV)

## Problem Statement

Implement a Q15 (signed 16-bit fixed-point) AXPY operation:

```
y[i] = sat_q15(a[i] + alpha * b[i])    for i in [0, n)
```

Where `sat_q15` clamps the result to the `int16_t` range `[-32768, 32767]`.

## Design Choices

### 1. Vector-Length Agnostic (VLA) Strip-Mining

The implementation uses the standard RVV strip-mining idiom:

```c
while (avl > 0) {
    size_t vl = __riscv_vsetvl_e16m4(avl);
    // ... process vl elements ...
    avl -= vl;
}
```

**Rationale:** This pattern is the idiomatic way to write portable RVV code. It adapts
automatically to any VLEN (128, 256, 512, 1024, ...) without recompilation. The hardware
returns the number of elements it can process in one pass via `vsetvl`, and we simply loop
until all `n` elements are consumed.

### 2. LMUL Selection: m4 (int16) / m8 (int32)

We chose `e16m4` for the 16-bit source/destination vectors, which means widened 32-bit
intermediates use `e32m8` (LMUL=8, the maximum).

**Rationale:**
- **Throughput:** Higher LMUL processes more elements per vector instruction, reducing
  loop overhead and improving throughput. With VLEN=128, m4 processes 32 int16 elements
  per iteration; with VLEN=256, 64 elements, etc.
- **Register pressure:** Peak usage analysis:
  - After loads: `va`(m4) + `vb`(m4) = 8 register groups
  - After `vwmul`: `va`(m4) + `prod`(m8) = 12 register groups (peak)
  - After `vwadd`: `acc`(m8) = 8 register groups
  - After `vnclip`: `vy`(m4) = 4 register groups
  - Peak = 12 out of 32 vector registers — fits comfortably.
- **Trade-off considered:** LMUL=2 (m2/m4) would halve throughput but leave more
  registers free for software pipelining or unrolling. For this simple loop body,
  register pressure is not an issue, so m4 maximizes throughput.

### 3. Instruction Sequence

The core computation uses only 4 vector instructions per loop iteration:

| Step | Instruction | Operation |
|------|------------|-----------|
| 1 | `vle16` x2 | Load `a[i]` and `b[i]` as int16 vectors |
| 2 | `vwmul.vx` | Widening multiply: `alpha * b[i]` -> int32 (exact, no overflow) |
| 3 | `vwadd.wv` | Widening add: `(int32)a[i] + prod[i]` -> int32 |
| 4 | `vnclip.wx` | Narrowing saturating clip: int32 -> int16 with saturation |

Plus one `vse16` store.

**Why `vwmul` + `vwadd.wv` instead of `vwmacc`?**

`vwmacc.vx` (widening multiply-accumulate) computes `acc += sext(b) * x`, which requires
the accumulator to already contain the widened `a[i]`. That would need an extra `vsext`
or `vwadd.vx(va, 0)` to widen `a` first. Our approach of `vwmul` followed by `vwadd.wv`
achieves the same result in 2 instructions without needing to pre-widen `a`.

An alternative sequence using `vwmacc` would be:
```
vwadd.vx  acc, va, 0     // widen a[i] to int32  (or vsext.vf2)
vwmacc.vx acc, alpha, vb  // acc += alpha * b[i]  -- WRONG: this ADDs to acc
```
This is incorrect without zeroing acc first. The correct alternative would be:
```
vsext.vf2 acc, va         // widen a[i] to int32
vwmacc.vx acc, alpha, vb  // acc += alpha * b[i]
```
This is also 2 widening instructions, so no advantage over our `vwmul` + `vwadd.wv`.

**Why `vnclip` for saturation?**

`vnclip.wx` with shift=0 provides hardware-accelerated saturating narrowing in a single
instruction. The alternative (manual clamping via `vmax` + `vmin` + `vnsra`) would
require 3 instructions. Since the shift amount is 0, the rounding mode (`vxrm`) has no
effect, but we explicitly set it to RNU (round-to-nearest-up) for clarity.

### 4. Correctness Argument

The scalar reference computes:
```c
int32_t acc = (int32_t)a[i] + (int32_t)alpha * (int32_t)b[i];
y[i] = sat_q15_scalar(acc);
```

Our RVV implementation computes the exact same arithmetic:
1. `vwmul.vx` sign-extends both `b[i]` (int16) and `alpha` (int16) to int32 before
   multiplying. The product fits in int32 since `|int16 * int16| <= 2^30 < 2^31`.
2. `vwadd.wv` sign-extends `a[i]` to int32 and adds to the int32 product. The sum
   `a[i] + alpha*b[i]` fits in int32 since `|a| + |alpha*b| <= 2^15 + 2^30 < 2^31`.
3. `vnclip` with shift=0 saturates the int32 result to `[-32768, 32767]`, identical
   to the `sat_q15_scalar` function.

Therefore, the output is bit-for-bit identical to the scalar reference.

### 5. Portability

- **RV32/RV64:** The code uses only `int16_t`, `int32_t`, and `size_t` types. No
  64-bit-specific types appear in the vector computation. `rdcycle` in the harness
  returns `uint64_t`, which is handled correctly on both RV32 (reading two CSRs)
  and RV64.
- **Any VLEN:** The VLA loop with `vsetvl` adapts automatically.
- **Fallback:** On non-RVV targets, `q15_axpy_rvv` transparently calls the scalar
  reference via the preprocessor guard.

## Performance Estimate (Back-of-Envelope)

### Scalar Reference

The inner loop per element:
- 1 load (`a[i]`), 1 load (`b[i]`), 1 multiply, 1 add, 1 saturation (branch or
  conditional move), 1 store = ~6-8 cycles/element on a simple in-order core.
- For N=4096: ~24,576-32,768 cycles.

### RVV Implementation

With VLEN=128, LMUL=4: each iteration processes 32 int16 elements.
- `vsetvl`: 1 cycle
- 2x `vle16`: 2 cycles (assuming 1 load/cycle, unit-stride)
- `vwmul.vx`: 1 cycle issue (pipelined)
- `vwadd.wv`: 1 cycle issue
- `vnclip.wx`: 1 cycle issue
- `vse16`: 1 cycle
- Loop overhead: ~2 cycles
- **Total: ~9 cycles per 32 elements = ~0.28 cycles/element**

For N=4096: 4096/32 = 128 iterations x ~9 cycles = ~1,152 cycles.

**Expected speedup: ~20-28x** over scalar (depending on the core's pipeline depth,
memory latency, and whether loads are unit-stride optimized).

With VLEN=256 (processing 64 elements/iteration): 64 iterations x ~9 cycles = ~576
cycles, potentially ~40-56x speedup.

*Note: Actual performance depends heavily on the microarchitecture, memory subsystem,
and whether the data fits in cache.*
