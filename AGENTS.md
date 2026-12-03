# Working in Inference Lab

## Purpose

Build bounded, reproducible inference, serving, numerical-parity, observability, and proposal-contract experiments. Read the architecture, protocol, and pinned source review before changing a harness or adding a backend adapter.

Keep contract logic, reference math, conformance checkers, and deterministic evaluation in a pure dependency-free Rust core (`unsafe_code = "forbid"`). Keep CLI parsing, filesystem publication, process invocation, clocks, network I/O, credentials, and device telemetry acquisition in explicit shells/adapters. Use pinned inputs and finite candidate, sequence, step, retry, duration, memory, and output bounds.

## Evidence rules

- Separate execution classes explicitly: `bounded_contract_harness` (deterministic pure-Rust verification of contracts, negative controls, and reference math), `unavailable_hardware_runtime` (physical GPU, Apple M2 Ultra, Tenstorrent P150, TPU v7x, AWS F2 FPGA, NVMe, or 27B serve not executed locally), and `blocked_on_artifacts` (upstream code, weights, reference, or license unavailable). Never conflate a contract harness or CPU reference with a physical hardware run.
- Record exact provenance for every run: hardware/device identity, backend/runtime/driver/kernel revision, model/checkpoint/effective-weight digests (with explicit digest algorithm), tokenizer and chat-template revisions, precision/quantization, batch/context/warm-cold state, exact command, and input hashes.
- Preserve non-collapsing outcomes: never collapse `accepted`, `invalid`, `unsupported`, `exhausted`, `timeout`, `oom`, `cancelled`, `internal_failure`, `unavailable_hardware_runtime`, or `blocked_on_artifacts` into zero, missing, or silent CPU/fallback execution.
- Missing, dropped, stale, overflowed, or unmapped telemetry is `unknown` or `incomplete`, never zero and never evidence of absence (e.g., absent throttle counters never prove no throttling). Do not subtract timestamps across distinct clock domains without a calibrated mapping and explicit uncertainty bounds.
- Vendor posts, X threads, blog posts, and paper numbers are strictly **unverified related work**. Never import external claims as acceptance gates, performance targets, or fabricated GPU/FPGA/TPU measurements.
- Retain every planned item (positive and negative candidates, failed/rejected/timed-out/OOM tasks, mismatched tokens, unresolved trace records) with explicit population denominators. Informational model confidence is never a consumer checker verdict.
- Keep hard consumer admission, tokenizer/template parity checks, and numerical correctness gates outside soft score composition. A faster candidate that fails correctness or parity is disqualified.
- Write each run into a fresh output directory (its parent must exist; never overwrite an existing directory) and write an empty `COMPLETE` marker **last**. `COMPLETE` means artifact publication finished; it never proves workload success or hardware qualification.
- Keep zero local `/home/` or user-specific filesystem paths in committed code, docs, tests, manifests, or retained logs.

## Boundaries

Do not build a production inference router, fleet scheduler, policy trainer, or replacement acceptance authority here:

- **Noble** owns its structured source representation, symbolic/CEGIS synthesis baseline (`cegis.mjs`), proofs, and kernel acceptance.
- **Compiler Lab** owns native candidate checks, source-proof intake, compiler-input reduction, and RTL/Verilog admission.
- **RSI Lab** owns recurrent-state learning, retention, promotion, and stateful agent protocols.
- **TT-Onix** owns physical Tenstorrent worker execution, device telemetry, and host gates.
- **Spark NixOS / Aspen / Molten / Kiln / Lattice / Animus / Systems Lab / ChaosControl** retain their respective runtime, reservation, scheduling, orchestration, and fault-replay authorities.

Adapters execute only explicitly selected resources. Repository bootstrap and harness runs must never start, stop, or evict resident model services or reconfigure host devices.

## Changes and validation

For every new experiment or semantic change, add or update an OpenSpec proposal, design, tasks, and requirement specs under `openspec/changes/` first. Check off tasks only from observed evidence.

Validate changes with:

- `cargo fmt --all --check`
- `cargo clippy --all-targets --locked -- -D warnings`
- `cargo test --locked --all-targets` and `cargo test --locked --doc`
- `nix flake check --no-update-lock-file --option builders ''` (or without `--option builders ''` on machines with configured remote builders)
- Two-run byte-identical output checks against retained `evidence/`.

Keep ad-hoc runs under ignored `runs/`. Never commit secrets, model weights, external eval corpora, private endpoints, or unbounded logs. Commit compact reviewed evidence only with SHA-256 manifests and explicit scope limitations.

## Engineering & Code-Quality Invariants

- **Move bug classes to compile-time errors**: Whenever fixing a runtime bug caused by a silent fallback (`sentinel_fallback`), wildcard catch-all (`_ =>`), implicit placeholder default (`explicit_defaults`), ignored `Result` / `#[must_use]` return value (`ignored_result`), unbounded buffer/collection growth (`unbounded_collection_growth`), stringly-typed dispatch, or swapped primitive arguments (`ambiguous_params`, `numeric_units`), encode the invariant in the type system so the bug class cannot compile again (exhaustive `match` over typed enums without silent wildcards, `const` invariant assertions, `#[must_use]` on fallible APIs, domain newtypes, explicit constructors, and bounded capacities).
- **Never paper over safety lints with suppressions**: Do not add new `#[allow(...)]` suppressions for bug-class lints (`catch_all_on_enum`, `foreign_enum_catch_all`, `state_machine_exhaustiveness`, `sentinel_fallback`, `ignored_result`, `unbounded_collection_growth`, `explicit_defaults`, `no_unwrap`, `no_panic`, `unchecked_narrowing`, `raw_arithmetic_overflow`). When touching a file with legacy suppressions, burn them down by fixing the root cause; once a lint reaches zero across a workspace, add it to the repo's CI / Octet forbidden-suppression ban list with a negative self-test.
- **Extract toward hexagonal / FCIS & share pure cores**: Whenever fixing a bug or editing a file, look for pure domain logic, state transitions, wire/data facts, or policies that can be extracted into a framework-free Functional Core behind explicit hexagonal ports/adapters. Share pure cores across components instead of duplicating wire constants or rules, and keep the base runtime a composable engine with domain features built as plugins over engine ports.

## Cross-Repo Rising-Tide Mandate (`OnixResearch` Labs + `lattice` + `rsi-lab`)

- **Fix bugs, issues, and improvements upstream immediately**: Whenever running an experiment or workflow surfaces a bug, limitation, missing primitive, or ergonomic gap in *any* OnixResearch repository (`lattice`, `rsi-lab`, `compiler-lab`, `data-lab`, `environment-lab`, `inference-lab`, `memory-lab`, `research-lab`, `systems-lab`, `trace-lab`, `noble`), do **not** work around it with a one-off local hack — dispatch a swarm worker to fix/implement it cleanly upstream in the owning repo, verify with tests & lints, merge/push to `main`, and update `rsi-lab` (and affected Lattice DAGs/bridges) to consume the improved upstream primitive.
- **Turn live experiment failures into permanent regression tests & typed invariants**: Every real fault caught during live GPU/fleet runs (e.g., conditional `Merge(First)` skip-propagation, `fs.protected_hardlinks` ownership mismatches, cold-start health-probe timeouts, Mamba-2 batching jitter, public-smoke pass skipping, or zero-leak schema mismatches) must become a deterministic unit/integration test and compile-time invariant in the owning lab repo so rising tides raise all ships.
- **Orchestrate multi-stage campaigns as Lattice DAGs**: Prefer declarative Lattice Nickel workflows (`workflows/*.ncl`) calling atomic, idempotent lab CLIs/stages over monolithic imperative scripts so every run exercises Lattice custody, replay, and resumption end-to-end.
## Lattice-First Orchestration Mandate

- **Orchestrate multi-step & multi-lab workflows in Lattice (`*.ncl`), not Python or Bash glue:** Whenever a workflow chains two or more stages, invokes multiple `OnixResearch/*-lab` binaries, fans out parallel checks/arms, or branches on pass/fail/promotion gates, author and run it as a typed **Lattice Nickel DAG (`*.ncl`)** via `lattice` (calling compiled Rust lab CLIs directly from Lattice nodes, using native `Condition`, `Merge(All)`, and `Merge(First)` edges) rather than writing sequential Python or Bash orchestrator scripts.
- **Keep leaf helpers thin and atomic:** Python or shell scripts are strictly for single-node atomic compute/adapters (e.g., thin JSON formatting, GPU worker kernels, or single-stage unit logic), never for multi-stage pipeline orchestration, ad-hoc retry loops, or stringing together multiple lab tools.
- **Fix Lattice upstream when orchestration hits a gap:** If a workflow cannot be expressed cleanly in Lattice (e.g., missing node policy, timeout/resume behavior, or conditional merge edge case), apply the **Cross-Repo Rising-Tide Mandate** — fix it upstream in `OnixResearch/lattice` with regression tests and merge to `main` instead of falling back to Python/Bash orchestration.
