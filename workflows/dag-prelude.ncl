# Shared Lattice Nickel DAG builders for inference-lab workflows.

{
  shell_node = fun node_id node_label first_port col row =>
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
    },

  merge_node = fun node_id node_label first_port inputs col row =>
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
    },

  shell_cfg = fun nid timeout cmd =>
    {
      node_id = nid,
      kind = "shell",
      command = cmd,
      cwd = [],
      env = [],
      timeout_secs = timeout,
      pipe_stdin = true,
    },

  merge_cfg = fun nid inputs =>
    {
      node_id = nid,
      kind = "merge",
      command = "",
      cwd = [],
      env = [],
      timeout_secs = 60,
      pipe_stdin = true,
      merge_policy = "all",
      merge_required_inputs = inputs,
    },
}
