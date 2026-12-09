# Qwen4-35B-A3B & Theta Weight-Space Cross-Lab Qualification DAG (Lattice Nickel)
#
# Multi-stage workflow orchestrated natively in Lattice (`*.ncl`):
#   [0: qwen4-moe-qualify]       (inference-lab: Qwen4 40L GDN+QSA+20B PLE + Ergo 1.1T Spark gates)
#   [1: theta-contract-suite]    (inference-lab: Theta 200M/1B/3B 8-control contract suite)
#   [2: theta-verify-live-probe] (inference-lab: fail-closed verifier over live GB10 GPU JSON receipt)
#   [3: merge-all]               (native Merge(all) fan-in barrier)
#   [4: seal-summary]            (emits deterministic completion summary)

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
    name = "qwen4-theta-prototype",
    description = "Parallel Qwen4-35B-A3B + Amazon Ergo qualification and Weight Space Labs Theta live GB10 probe verification via inference-lab",
    created = "2026-12-09T17:45:00Z",
    modified = "2026-12-09T17:45:00Z",
  },
  nodes = [
    shell_node 0 "qwen4-moe-qualify" 0 0 0,
    shell_node 1 "theta-contract-suite" 4 0 1,
    shell_node 2 "theta-verify-live-probe" 8 0 2,
    merge_node 3 "merge-all" 12 ["qwen4", "theta_contract", "theta_live"] 1 1,
    shell_node 4 "seal-summary" 16 2 1,
  ],
  edges = [
    { source = 1, target = 12 },
    { source = 5, target = 13 },
    { source = 9, target = 14 },
    { source = 15, target = 16 },
  ],
  configs = [
    shell_cfg 0 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/qwen4-moe-qualify\"; \"$INFLAB_BIN\" qwen4-moe-qualify --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    shell_cfg 1 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/theta-contract-suite\"; \"$INFLAB_BIN\" theta-weight-space --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    shell_cfg 2 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/theta-live-probe\"; \"$INFLAB_BIN\" theta-weight-space --verify-probe --input \"$THETA_LIVE_PROBE_JSON\" --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    {
      node_id = 3,
      kind = "merge",
      command = "",
      cwd = [],
      env = [],
      timeout_secs = 60,
      pipe_stdin = true,
      merge_policy = "all",
      merge_required_inputs = ["qwen4", "theta_contract", "theta_live"],
    },
    shell_cfg 4 60 "set -eu; printf 'qwen4-theta-prototype: COMPLETE (%s)' \"$INFLAB_RUN_ROOT\"",
  ],
}
