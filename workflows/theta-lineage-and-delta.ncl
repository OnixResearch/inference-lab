# Theta-3B Delta-Space, SVD-Balanced LoRA & Multi-Checkpoint Lineage Verification DAG (Lattice Nickel)
#
# Multi-stage workflow orchestrated natively in Lattice (`*.ncl`):
#   [0: theta-verify-probe]   (inference-lab: fail-closed check over live SVD-LoRA + Delta probe JSON)
#   [1: theta-verify-lineage] (inference-lab: fail-closed check over 8-ckpt lineage & delta composition JSON)
#   [2: qwen4-moe-qualify]    (inference-lab: Qwen4-35B-A3B + Ergo 1.1T Spark GB10 contract)
#   [3: merge-all]            (native Merge(all) fan-in barrier)
#   [4: seal-summary]         (emits completion summary)

let shell_node = fun node_id node_label first_port col row =>
  {
    id = node_id,
    label = node_label,
    x = col * 28,
    y = row * 8,
    input_ports = [ { id = first_port, label = "stdin", type_tag = "string" } ],
    output_ports = [
      { id = first_port + 1, label = "stdout", type_tag = "string" },
      { id = first_port + 2, label = "stderr", type_tag = "string" },
      { id = first_port + 3, label = "exit", type_tag = "exitcode" },
    ],
  }
in
let merge_node = fun node_id node_label first_port inputs col row =>
  let n = std.array.length inputs in
  {
    id = node_id,
    label = node_label,
    x = col * 28,
    y = row * 8,
    input_ports =
      std.array.map_with_index
        (fun i lbl => { id = first_port + i, label = lbl, type_tag = "any" })
        inputs,
    output_ports = [ { id = first_port + n, label = "merged", type_tag = "any" } ],
  }
in
let shell_cfg = fun nid timeout cmd =>
  {
    node_id = nid,
    kind = "shell",
    command = cmd,
    cwd = [],
    env = [],
    timeout_secs = timeout,
    pipe_stdin = true,
  }
in
{
  meta = {
    name = "theta-lineage-and-delta",
    description = "Verify live Theta-3B SVD-balanced LoRA, delta-space head.out composition, and 8-checkpoint sibling-vs-placebo latent lineage via inference-lab",
    created = "2026-12-09T18:25:00Z",
    modified = "2026-12-09T18:25:00Z",
  },
  nodes = [
    shell_node 0 "theta-verify-probe" 0 0 0,
    shell_node 1 "theta-verify-lineage" 4 0 1,
    shell_node 2 "qwen4-moe-qualify" 8 0 2,
    merge_node 3 "merge-all" 12 ["probe", "lineage", "qwen4"] 1 1,
    shell_node 4 "seal-summary" 16 2 1,
  ],
  edges = [
    { source = 1, target = 12 },
    { source = 5, target = 13 },
    { source = 9, target = 14 },
    { source = 15, target = 16 },
  ],
  configs = [
    shell_cfg 0 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/theta-probe\"; \"$INFLAB_BIN\" theta-weight-space --verify-probe --input \"$THETA_LIVE_PROBE_JSON\" --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    shell_cfg 1 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/theta-lineage\"; \"$INFLAB_BIN\" theta-weight-space --verify-lineage --input \"$THETA_LINEAGE_JSON\" --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    shell_cfg 2 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/qwen4-qualify\"; \"$INFLAB_BIN\" qwen4-moe-qualify --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    {
      node_id = 3,
      kind = "merge",
      command = "",
      cwd = [],
      env = [],
      timeout_secs = 60,
      pipe_stdin = true,
      merge_policy = "all",
      merge_required_inputs = ["probe", "lineage", "qwen4"],
    },
    shell_cfg 4 60 "set -eu; printf 'theta-lineage-and-delta: COMPLETE (%s)' \"$INFLAB_RUN_ROOT\"",
  ],
}
