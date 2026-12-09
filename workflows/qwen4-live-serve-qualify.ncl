# Qwen4-35B-A3B Live DGX Spark GB10 Serve Qualification DAG (Lattice Nickel)
#
# Multi-stage workflow orchestrated natively in Lattice (`*.ncl`):
#   [0: qwen4-contract]          (inference-lab: Qwen4 40L GDN+QSA+20B PLE + Ergo 1.1T Spark gates)
#   [1: qwen4-verify-live-serve] (inference-lab: fail-closed check over live GB10 serve JSON receipt)
#   [2: merge-all]               (native Merge(all) fan-in barrier)
#   [3: seal-summary]            (emits deterministic completion summary)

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
    name = "qwen4-live-serve-qualify",
    description = "Parallel Qwen4-35B-A3B GB10 bounded contract and fail-closed live serve receipt verification via inference-lab",
    created = "2026-12-09T18:35:00Z",
    modified = "2026-12-09T18:35:00Z",
  },
  nodes = [
    shell_node 0 "qwen4-contract" 0 0 0,
    shell_node 1 "qwen4-verify-live-serve" 4 0 1,
    merge_node 2 "merge-all" 8 ["contract", "live_serve"] 1 0,
    shell_node 3 "seal-summary" 11 2 0,
  ],
  edges = [
    { source = 1, target = 8 },
    { source = 5, target = 9 },
    { source = 10, target = 11 },
  ],
  configs = [
    shell_cfg 0 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/qwen4-contract\"; \"$INFLAB_BIN\" qwen4-moe-qualify --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    shell_cfg 1 120 "set -eu; OUT=\"$INFLAB_RUN_ROOT/qwen4-live-serve\"; \"$INFLAB_BIN\" qwen4-moe-qualify --verify-live-serve --input \"$QWEN4_LIVE_SERVE_JSON\" --out \"$OUT\" >/dev/null; printf '%s' \"$OUT\"",
    {
      node_id = 2,
      kind = "merge",
      command = "",
      cwd = [],
      env = [],
      timeout_secs = 60,
      pipe_stdin = true,
      merge_policy = "all",
      merge_required_inputs = ["contract", "live_serve"],
    },
    shell_cfg 3 60 "set -eu; printf 'qwen4-live-serve-qualify: COMPLETE (%s)' \"$INFLAB_RUN_ROOT\"",
  ],
}
