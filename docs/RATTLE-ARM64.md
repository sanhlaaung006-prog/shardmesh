# Rattle on ARM64/Android — feasibility analysis

Question: *can we rewrite/port Rattle to arm64 so verified code runs on phones?*

Short answer: **not as a verified port in any small effort** — but there are two
pragmatic paths that get Rattle-built code onto phones, and one long-term path
that is a real formal-methods research program. Analysis based on the actual
`anthropics/rattle` tree (cloned 2026-12-21).

## What Rattle actually is (relevant parts)

- `rattle/compiler/backend/` — codegen (`abi/`, `codegen/`, `bodies/`) **plus**
  `refinement/` (the proofs: `assembly/`, `behavior/`, `function/`, `linux/`,
  `model/`). The backend is not "a backend"; it is a backend *with a machine-
  checked semantics-preservation proof against a formal x86-64 + Linux model*.
- `x86-model/` — the formal processor model the proofs end at (a project
  artifact as large as the compiler itself).
- Language-level target list: crates declare `#![targets("x86_64-linux")]`.
  From `docs/REFERENCE.md`: *"That is the only target so far."*
- Output: static musl x86-64 Linux executables (no glibc).
- Bootstrap: `bootstrap.sh` stages 0–5 (AnTT via cargo → self-hosted compiler
  stages → byte-identical fixpoint). Documented cost: **4–6 h on 12 cores /
  32 GiB**. No prebuilt release binaries exist.

## Why a true arm64 port is a research program

To keep Rattle's *reason to exist* (proofs down to the executing bytes), an
arm64 target needs all of:

1. **AArch64 codegen + AAPCS64 ABI** in `compiler/backend/` — the tractable
   part (classical compiler work).
2. **A formal model of ARM64 + Linux** comparable to `x86-model/` — the hard
   part. The x86 model boots Linux and runs GCC/Python/Doom; building its ARM
   sibling is a multi-person-year artifact.
3. **AnTT refinement proofs** for the new backend against that model
   (the `refinement/` structure duplicated for ARM semantics).
4. Toolchain/`targets()` plumbing + a second bootstrap story.

Estimate: a formal-methods research project (person-years), not a port.
Rattle is also an unmaintained research preview (Apache-2.0, so forking is
legal; Anthropic accepts no contributions).

Additional local constraint: this sandbox (2 cores / ~1.5 GiB RAM) cannot even
bootstrap the existing x86 toolchain (needs 12 cores / 32 GiB), so any
compiler-side work must happen on beefier infrastructure.

## Practical paths (ordered by effort)

### Path A — emulation bridge (recommended now)
Run Rattle's x86-64 **static musl** binaries on the phone under an
x86-64 userspace emulator (qemu-user built for Android arm64; or FEX-Emu).

- Preserves the verified bytes exactly — the artifact that was proved is the
  artifact that executes (trust shifts to the emulator, like any hypervisor
  story; state this honestly in the paper).
- Slow is explicitly acceptable (research spec).
- Fits the app: ShardMesh Android shell runs a `rattle-engine` binary under
  qemu for the verified inference/protocol core, Rust handles sockets/UI.
- Work: package qemu-user-x86_64 (Termux publishes aarch64 builds; or
  cross-compile with the NDK) + JNI process bridge.

### Path B — unverified AArch64 backend fork
Add an AArch64 codegen with **no refinement proofs** — proofs stop at MIR
(whose semantics *are* defined; the frontend is already trusted-unproved).
This is a months-scale compiler task and needs a beefy build machine; it buys
native speed but loses the end-to-end guarantee. Good follow-up once Path A
produces results.

### Path C — full verified port (long-term research)
ARM64 formal model + refinement proofs as above. The right academic project
for a lab with formal-methods students; not a software task.

## Decision log

- 2026-12-21: analysis written; Path A (emulation bridge) shortlisted.
- 2026-12-21: after weighing cost (32 GB / 12-core bootstrap, AnTT proof
  overhead, x86 emulation on phones, unmaintained preview), the user
  decided to **drop Rattle entirely**. Rust + TypeScript remain the
  implementation stack; this document is kept as the research record.
