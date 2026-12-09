# Qwen4-35B-A3B Live DGX Spark GB10 Serve Qualification DAG (Lattice Nickel)
#
# Multi-stage workflow orchestrated natively in Lattice (`*.ncl`):
#   [0: qwen4-contract]          (inference-lab: Qwen4 40L GDN+QSA+20B PLE + Ergo 1.1T Spark gates)
#   [1: qwen4-verify-live-serve] (inference-lab: fail-closed check over live GB10 serve JSON receipt)
#   [2: merge-all]               (native Merge(all) fan-in barrier)
#   [3: seal-summary]            (emits deterministic completion summary)

let prelude = import "./dag-prelude.ncl" in
{
  meta = {
    name = "qwen4-live-serve-qualify",
    description = "Parallel Qwen4-35B-A3B GB10 bounded contract and fail-closed live serve receipt verification via inference-lab",
    created = "2026-12-09T18:35:00Z",
    modified = "2026-12-09T18:35:00Z",
  },
  nodes = [
    prelude.shell_node 0 "qwen4-contract" 0 0 0,
    prelude.shell_node 1 "qwen4-verify-live-serve" 4 0 1,
    prelude.merge_node 2 "merge-all" 8 ["contract", "live_serve"] 1 0,
    prelude.shell_node 3 "seal-summary" 11 2 0,
  ],
  edges = [
    { source = 1, target = 8 },
    { source = 5, target = 9 },
    { source = 10, target = 11 },
  ],
  configs = [
    prelude.shell_cfg 0 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/qwen4-contract\"; \"$INFLAB_BIN\" qwen4-moe-qualify --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    prelude.shell_cfg 1 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/qwen4-live-serve\"; \"$INFLAB_BIN\" qwen4-moe-qualify --verify-live-serve --input \"$QWEN4_LIVE_SERVE_JSON\" --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    prelude.merge_cfg 2 ["contract", "live_serve"],
    prelude.shell_cfg 3 60 "set -eu; printf 'qwen4-live-serve-qualify: COMPLETE (%s)' \"$INFLAB_RUN_ROOT\"",
  ],
}
