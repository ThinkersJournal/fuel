# fuel-aocl-cpu-backend

AMD AOCL-BLAS-backed CPU executor for the fuel lazy-graph layer.

Part of the [Fuel](https://github.com/ThinkersJournal/fuel) workspace: a DAG-first, lazy-only ML framework for Rust. Licensed under MIT OR Apache-2.0.

## Running the tests on Windows

AOCL BLIS imports `libiomp5md.dll` (Intel OpenMP): without it the test executable exits with `0xc0000135` (`STATUS_DLL_NOT_FOUND`). Add `C:\Program Files\AMD\AOCL-Windows\amd-blis\lib\LP64` and `C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin` to `PATH`, then `cargo test -p fuel-aocl-cpu-backend` (measured: 4 passed, 0 failed at aocl 0.2.5 and at 0.5.0). The one ignored doctest is a ```` ```ignore ```` fence on an illustrative wiring sample (`extend_global_bindings(register_aocl_cpu_kernels)`), not a test that could run.
