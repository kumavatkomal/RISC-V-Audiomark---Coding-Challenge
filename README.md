# RISC-V Audiomark: Q15 Saturating AXPY (RVV)

Vectorized implementation of a Q15 saturating multiply-accumulate using RISC-V Vector (RVV) intrinsics.

## Function

```c
void q15_axpy_rvv(const int16_t *a, const int16_t *b, int16_t *y, int n, int16_t alpha);
```

Computes `y[i] = sat_q15(a[i] + alpha * b[i])` for all `i` in `[0, n)`, where `sat_q15` clamps to `[-32768, 32767]`.

## Project Structure

```
.
├── Makefile                  # Build system (cross-compilation)
├── src/
│   └── q15_axpy_challenge.c  # RVV implementation + scalar reference + harness
├── docs/
│   └── DESIGN.md             # Design choices and performance analysis
└── README.md
```

## Prerequisites

You need a RISC-V cross-compiler toolchain with RVV support:

```bash
# Option 1: Build from source
git clone https://github.com/riscv-collab/riscv-gnu-toolchain
cd riscv-gnu-toolchain
./configure --prefix=/opt/riscv --with-arch=rv32imcbv --with-abi=ilp32
make

# Option 2: Use a pre-built toolchain (if available for your distro)
```

For simulation, install one of:
- **Spike** + proxy kernel (`pk`): https://github.com/riscv-software-src/riscv-isa-sim
- **QEMU** (user-mode): `apt install qemu-user` or build from source

## Build

```bash
# Default: RV32 with vector extension
make

# RV64 variant
make CC=riscv64-unknown-elf-gcc ARCH=rv64gcv ABI=lp64d

# View disassembly (verify vector instructions are emitted)
make dump
```

## Run

```bash
# On Spike simulator
make run-spike

# On QEMU user-mode emulation
make run-qemu
```

Expected output:
```
Cycles ref: <N>
Verify RVV: OK (max diff = 0)
Cycles RVV: <M>
```

`max diff = 0` confirms bit-for-bit correctness against the scalar reference.

## Design

See [docs/DESIGN.md](docs/DESIGN.md) for detailed design choices, instruction selection rationale, and back-of-envelope performance estimates.

### Key decisions:
- **VLA strip-mining** with `vsetvl` for portability across any VLEN
- **LMUL=4** (e16m4 / e32m8) to maximize elements processed per iteration
- **4-instruction core:** `vle16` -> `vwmul.vx` -> `vwadd.wv` -> `vnclip.wx` -> `vse16`
- **vnclip** for single-instruction saturating narrowing (vs 3-instruction clamp+shift)
- **Estimated speedup: ~20-28x** over scalar (VLEN=128), ~40-56x (VLEN=256)
