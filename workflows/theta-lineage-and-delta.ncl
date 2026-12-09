# Theta-3B Delta-Space, SVD-Balanced LoRA & Multi-Checkpoint Lineage Verification DAG (Lattice Nickel)
#
# Multi-stage workflow orchestrated natively in Lattice (`*.ncl`):
#   [0: theta-verify-probe]   (inference-lab: fail-closed check over live SVD-LoRA + Delta probe JSON)
#   [1: theta-verify-lineage] (inference-lab: fail-closed check over 8-ckpt lineage & delta composition JSON)
#   [2: qwen4-moe-qualify]    (inference-lab: Qwen4-35B-A3B + Ergo 1.1T Spark GB10 contract)
#   [3: merge-all]            (native Merge(all) fan-in barrier)
#   [4: seal-summary]         (emits completion summary)

let prelude = import "./dag-prelude.ncl" in
{
  meta = {
    name = "theta-lineage-and-delta",
    description = "Verify live Theta-3B SVD-balanced LoRA, delta-space head.out composition, and 8-checkpoint sibling-vs-placebo latent lineage via inference-lab",
    created = "2026-12-09T18:25:00Z",
    modified = "2026-12-09T18:25:00Z",
  },
  nodes = [
    prelude.shell_node 0 "theta-verify-probe" 0 0 0,
    prelude.shell_node 1 "theta-verify-lineage" 4 0 1,
    prelude.shell_node 2 "qwen4-moe-qualify" 8 0 2,
    prelude.merge_node 3 "merge-all" 12 ["probe", "lineage", "qwen4"] 1 1,
    prelude.shell_node 4 "seal-summary" 16 2 1,
  ],
  edges = [
    { source = 1, target = 12 },
    { source = 5, target = 13 },
    { source = 9, target = 14 },
    { source = 15, target = 16 },
  ],
  configs = [
    prelude.shell_cfg 0 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/theta-probe\"; \"$INFLAB_BIN\" theta-weight-space --verify-probe --input \"$THETA_LIVE_PROBE_JSON\" --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    prelude.shell_cfg 1 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/theta-lineage\"; \"$INFLAB_BIN\" theta-weight-space --verify-lineage --input \"$THETA_LINEAGE_JSON\" --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    prelude.shell_cfg 2 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/qwen4-qualify\"; \"$INFLAB_BIN\" qwen4-moe-qualify --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    prelude.merge_cfg 3 ["probe", "lineage", "qwen4"],
    prelude.shell_cfg 4 60 "set -eu; printf 'theta-lineage-and-delta: COMPLETE (%s)' \"$INFLAB_RUN_ROOT\"",
  ],
}
