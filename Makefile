# Toolchain configuration
# Override on command line: make CC=riscv64-unknown-elf-gcc ARCH=rv64gcv ABI=lp64d
CC      ?= riscv32-unknown-elf-gcc
ARCH    ?= rv32imcbv
ABI     ?= ilp32
OBJDUMP ?= $(subst gcc,objdump,$(CC))

CFLAGS  = -march=$(ARCH) -mabi=$(ABI) -O2 -Wall -Wextra
LDFLAGS =

SRC     = src/q15_axpy_challenge.c
ELF     = q15_axpy.elf
DUMP    = q15_axpy.dump

.PHONY: all clean dump run-spike run-qemu

all: $(ELF)

$(ELF): $(SRC)
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

dump: $(ELF)
	$(OBJDUMP) -d $(ELF) > $(DUMP)
	@echo "Disassembly written to $(DUMP)"

# Run on Spike (RISC-V ISA simulator)
# Requires: spike and pk (proxy kernel) installed
run-spike: $(ELF)
	spike --isa=$(ARCH) pk $(ELF)

# Run on QEMU user-mode
# Requires: qemu-riscv32 (or qemu-riscv64) installed
run-qemu: $(ELF)
	qemu-riscv32 $(ELF)

clean:
	rm -f $(ELF) $(DUMP)
