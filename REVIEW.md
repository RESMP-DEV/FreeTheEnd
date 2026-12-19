<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/FreeTheEnd

## What matters

- FreeTheEnd is a GPU-accelerated Minecraft 1.8.9 simulator for RL speedrun training that strips rendering and runs physics as Vulkan compute shaders.
- Preserve the mathematical objective, units, constraints, boundary conditions, and deterministic seed flow; comparisons use the same workload and stopping conditions.
- Checkpoint/resume, parallel aggregation, and numerical edge cases must not duplicate, omit, or reorder material results.
- Throughput is a headline property: 64 environments at 264,000 steps/sec and 256 at 615,000 steps/sec.
- The CPU backend (`cmake -DCPU_ONLY=ON`) exists for CI and development without a GPU.

## Blocking

- A change that makes a comparison use a different workload or stopping condition.
- A checkpoint/resume or parallel aggregation change that can duplicate, omit, or reorder results.
- An algorithmic claim without a matched baseline or invariant/property check.
- A change to `cpp/` that does not rebuild `mc189_core` and rerun the tests.
- A change to the deterministic seed flow that breaks reproducibility.

## Accepted

- The CPU backend is for CI and development without a GPU; it is not the headline throughput path.
- Rendering is stripped by design: no visual output is expected from the simulator.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `uv run pytest tests/ -v` passes on the change, with its exit code in the PR body.
- The C++ extension builds with `cd cpp/build && cmake .. && cmake --build . && cd ../..`.
- `cmake -DCPU_ONLY=ON ..` builds the CPU-only backend.

<!-- Tool settings live in .openrabbit.yaml under reviews.tools, never in this file. -->
