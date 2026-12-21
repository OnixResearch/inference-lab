#!/usr/bin/env python3
"""Opt-in physical Qwen3 benchmark for the Nix mlx-omarchy v0.7.41 wrapper."""

import argparse
import ctypes
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import json
import os
import re
import selectors
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
MODEL_SHA256 = {
    "config.json": "574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849",
    "model.safetensors": "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "4397cc477eb6d79715ccd2000accd6b3531928f30029665832fa1b255f24d2b9",
    "chat_template.jinja": "40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541",
}
RUNTIME_RELEASE = "v0.7.41"
RUNTIME_REVISION = "8380f0020708d1b14c1a7e5ff912fd2a8134be08"
MLX_VERSION = "0.32.4.dev202611111431+8380f002"
LM_VERSION = "0.31.3"
VENDOR_ARCHIVE_SHA256 = "bcffb15979dcb9fad0c43920af00de55b38c0bc584a7a11160bbdd618a514e22"
VENDOR_MANIFEST_SHA256 = "e8d0a88bf0a4e954b8f1140d0a01b7ae847e0e9553ef7166d840fe48d2b897e7"
SHAPES = (512, 4096)
GENERATED = 64
WARMUP = 4
VOCAB_SIZE = 151936
WORKER_SECONDS = 60
OUTPUT_LIMIT = 256 * 1024
ARMS = {
    "baseline": {},
    "rmsnorm": {"MLX_OMARCHY_NORM_APPLE_2560": "1"},
    "prefill-1024": {},
    "compile-off": {"MLX_DISABLE_COMPILE": "1"},
    "qmm-2x16": {"MLX_OMARCHY_QMM_GEOM": "2x16"},
    "sdpa-split": {"MLX_OMARCHY_SDPA_DECODE_SPLIT": "1"},
    # Two-factor interaction arm; screen both single factors first.
    "decode-combined": {"MLX_OMARCHY_QMM_GEOM": "2x16", "MLX_OMARCHY_SDPA_DECODE_SPLIT": "1"},
    "decode-combined-1024": {"MLX_OMARCHY_QMM_GEOM": "2x16", "MLX_OMARCHY_SDPA_DECODE_SPLIT": "1"},
}
LOADER_ENV = ("LD_LIBRARY_PATH", "VK_DRIVER_FILES", "VK_ICD_FILENAMES")
COMMON_ENV = {
    "LC_ALL": "C.UTF-8",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
PHYSICAL = "physical_hardware_runtime"
UNAVAILABLE = "unavailable_hardware_runtime"
BLOCKED = "blocked_on_artifacts"
WIRE = b"MLX_BENCHMARK "
TRACES = (
    "gpu_primitive_dispatches", "vk_submissions", "vk_buffer_copies",
    "vk_buffer_fills", "vk_compute_dispatches", "omarchy_finalize_calls",
    "commit_calls_with_work", "commit_calls_noop", "barriers_emitted", "barriers_skipped",
)


class Refused(Exception):
    def __init__(self, outcome, detail):
        super().__init__(detail)
        self.outcome = outcome


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(hex_value):
    return {"algorithm": "sha256", "hex": hex_value}


def ids_digest(ids):
    data = json.dumps(ids, separators=(",", ":")).encode("ascii")
    return digest(hashlib.sha256(data).hexdigest())


def prompt_ids(length):
    # Prefixes of the same deterministic sequence of non-special vocabulary IDs.
    return [256 + ((104729 * i + 1337) % 8192) for i in range(length)]


def chunk_size(arm):
    return 1024 if arm in {"prefill-1024", "decode-combined-1024"} else 2048


def safe_text(text):
    # Keep diagnostic content, but not arbitrary paths from loaders/exceptions.
    return re.sub(r"(?<![\w.)\]])(?:~/|/)[^\s\"'<>),;]*", "<path>", str(text))


def public_path(path):
    path = str(path)
    return path if path.startswith(("/nix/store/", "/run/opengl-driver/")) else Path(path).name


def platform_gate():
    host = os.uname()
    if (host.sysname, host.machine) != ("Linux", "aarch64"):
        raise Refused(UNAVAILABLE, "requires Linux AArch64 on Apple M2 Ultra")
    if not sys.flags.isolated or sys.version_info[:2] != (3, 14):
        raise Refused(UNAVAILABLE, "invoke the installed mlx-omarchy Python 3.14 with -I")


def artifacts(model, vendor, observed):
    if not model.is_dir() or not vendor.is_dir():
        raise Refused(BLOCKED, "stage the local checkpoint and the verified vendor site first")
    if {p.name for p in model.glob("model*.safetensors")} != {"model.safetensors"}:
        raise Refused(BLOCKED, "load_model must see exactly the pinned model.safetensors shard")
    if (model / "generation_config.json").exists():
        raise Refused(BLOCKED, "stage without generation_config.json (load_model would read it)")
    for name, expected in MODEL_SHA256.items():
        if not (model / name).is_file():
            raise Refused(BLOCKED, f"missing {name}")
        observed[name] = digest(sha256(model / name))
        if observed[name] != digest(expected):
            raise Refused(BLOCKED, f"wrong SHA-256 for {name}")
    if importlib.machinery.PathFinder.find_spec("mlx", [str(vendor)]) is not None:
        raise Refused(BLOCKED, "vendor site must not contain MLX itself")
    manifest = vendor / "WHEELSET.SHA256"
    if not manifest.is_file():
        raise Refused(BLOCKED, "missing verified vendor-site WHEELSET.SHA256")
    observed[manifest.name] = digest(sha256(manifest))
    if observed[manifest.name] != digest(VENDOR_MANIFEST_SHA256):
        raise Refused(BLOCKED, "wrong SHA-256 for the verified vendor-site manifest")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        path = (vendor / name.removeprefix("*")).resolve()
        if not path.is_relative_to(vendor) or not path.is_file() or sha256(path) != expected:
            raise Refused(BLOCKED, f"vendor wheel file missing or differs from manifest: {Path(name).name}")


def mapped_libraries(icd):
    # Capture what was loaded, not an unrelated libvulkan found on disk.
    lib = Path(json.loads(icd.read_text(encoding="utf-8"))["ICD"]["library_path"])
    resolved = (icd.parent / lib).resolve() if lib.is_absolute() or lib.parent != Path(".") else None
    files = set()
    for line in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/") and not fields[5].endswith(" (deleted)"):
            files.add(Path(fields[5]))
    groups = {
        "vulkan_loader": [p for p in files if re.fullmatch(r"libvulkan\.so(?:\.\d+)*", p.name)],
        "honeykrisp_icd": [p for p in files if (p == resolved if resolved else p.name == lib.name)],
    }
    if any(len(paths) != 1 for paths in groups.values()):
        raise Refused(UNAVAILABLE, "could not bind the mapped Vulkan loader and selected Honeykrisp ICD")
    return {key: file_identity(paths[0]) for key, paths in groups.items()}


def file_identity(path):
    return {"path": public_path(path), "digest": digest(sha256(path))}


def runtime():
    platform_gate()
    try:
        release = importlib.metadata.version("mlx-omarchy")
        if release != MLX_VERSION:
            raise Refused(UNAVAILABLE, "installed MLX is not the pinned v0.7.41 wheel")
        mx = importlib.import_module("mlx.core")
    except ImportError as exc:
        raise Refused(UNAVAILABLE, f"pinned mlx-omarchy runtime not importable: {exc}") from exc
    device = mx.Device(mx.gpu, 0)
    if not mx.is_available(device):
        raise Refused(UNAVAILABLE, "MLX did not expose GPU device 0")
    info = dict(mx.device_info(device))
    if (info.get("simulated") or info.get("architecture") != "honeykrisp"
            or info.get("driver", "").casefold() != "honeykrisp"
            or not re.search(r"\bG14D\b", info.get("device_name", ""))
            or "apple,t6022" not in info.get("chip_compatible", "").split()):
        raise Refused(UNAVAILABLE, f"GPU 0 is not physical Apple M2 Ultra G14D/Honeykrisp: {info}")
    mx.set_default_device(device)
    if mx.default_device() != device:
        raise Refused(UNAVAILABLE, "MLX did not select GPU device 0 as its default")
    core = Path(mx.__file__).resolve()
    library = core.parent / "lib" / "libmlx.so"
    icd = Path(info["icd_path"])
    info["icd_path"] = public_path(icd)
    provenance = {
        "device": info,
        "device_index": 0,
        "python_version": sys.version.split()[0],
        "python": file_identity(Path(sys.executable).resolve()),
        "mlx_version": release,
        "mlx_core": file_identity(core),
        "libmlx": file_identity(library),
        "icd_manifest": file_identity(icd),
        **mapped_libraries(icd),
    }
    return mx, library, provenance


def trace_reader(path):
    # Passive process counters only. Do not enable logging, profiling or timestamps on GPU.
    try:
        library = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        probe = library.mlx_omarchy_trace_snapshot_abi_size
        read_snapshot = library.mlx_omarchy_trace_snapshot
    except (AttributeError, OSError):
        return None, "unknown: passive snapshot symbols unavailable"
    layout = ctypes.c_uint64 * len(TRACES)
    probe.argtypes = []
    probe.restype = ctypes.c_uint64
    if probe() != ctypes.sizeof(layout):
        return None, "unknown: passive snapshot ABI size differs"
    read_snapshot.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    read_snapshot.restype = None

    def snapshot():
        values = layout()
        read_snapshot(values)
        return values

    return snapshot, "observed"


def generate(mx, module, model, prompt, count, chunk, read_trace=None):
    # The pinned generator owns a fresh KV cache and pipelines one extra step.
    # Its yielded IDs have already crossed a host scalar (.item()) boundary.
    gen = module.generate_step(prompt, model, max_tokens=count, prefill_step_size=chunk, kv_bits=None)
    mx.synchronize(module.generation_stream)
    before = read_trace() if read_trace else None
    start = time.monotonic_ns()
    ids, stamps = [], []
    for _ in range(count):
        token, _ = next(gen)
        stamps.append(time.monotonic_ns() - start)
        if type(token) is not int or not 0 <= token < VOCAB_SIZE:
            raise Refused("internal_failure", "generation yielded an invalid token ID")
        ids.append(token)
    if next(gen, None) is not None:
        raise Refused("internal_failure", "generation yielded too many tokens")
    # Drain lookahead outside host-visible token timing before reusing/releasing state.
    mx.synchronize(module.generation_stream)
    if before is None:
        return ids, stamps, None
    after = read_trace()
    counts = dict(zip(TRACES, (y - x for x, y in zip(before, after))))
    if any(delta < 0 for delta in counts.values()):
        raise Refused("internal_failure", "passive trace counters regressed during generation")
    if min(counts["vk_submissions"], counts["vk_compute_dispatches"], counts["gpu_primitive_dispatches"]) <= 0:
        raise Refused(UNAVAILABLE, "passive counters did not confirm GPU work")
    return ids, stamps, counts


def failure(exc, default):
    detail = safe_text(f"{type(exc).__name__}: {exc}")[:768]
    if isinstance(exc, Refused):
        outcome = exc.outcome
    elif isinstance(exc, MemoryError) or re.search(
        r"out[ _-]of[ _-](?:device[ _-]|host[ _-])?memory|memory limit exceeded|bad_alloc", detail, re.I
    ):
        outcome = "oom"
    elif isinstance(exc, KeyboardInterrupt):
        outcome = "cancelled"
    else:
        outcome = default
    return {"outcome": outcome, "detail": detail}


def emit(**record):
    print(WIRE.decode("ascii") + json.dumps(record, ensure_ascii=True, allow_nan=False), flush=True)


def worker(model_dir, vendor, arm):
    # Protect the prepared vendor site from bytecode writes; never process its .pth files.
    sys.dont_write_bytecode = True
    stage, shape = UNAVAILABLE, None
    provenance = None
    try:
        mx, library, provenance = runtime()
        stage = BLOCKED
        sys.path.insert(0, str(vendor))
        lm = importlib.import_module("mlx_lm")
        if lm.__version__ != LM_VERSION or not Path(lm.__file__).resolve().is_relative_to(vendor):
            raise Refused(BLOCKED, "the explicit vendor site must supply mlx_lm 0.31.3")
        utils = importlib.import_module("mlx_lm.utils")
        generation = importlib.import_module("mlx_lm.generate")
        lm_root = Path(lm.__file__).parent
        provenance["mlx_lm"] = {
            "version": lm.__version__,
            "source": {name: digest(sha256(lm_root / name)) for name in (
                "__init__.py", "_version.py", "utils.py", "generate.py", "models/cache.py", "models/qwen3.py",
            )},
        }
        stage = "internal_failure"
        provenance["mlx_stock_allocator_limit_bytes"] = mx.get_memory_limit()
        emit(provenance=provenance)
        model, config = utils.load_model(model_dir, lazy=False, strict=True)
        quant = config["quantization"]
        if (config["model_type"], config["hidden_size"], config["vocab_size"],
                config["torch_dtype"], quant["bits"], quant["group_size"], quant.get("mode", "affine")) != (
                "qwen3", 2560, VOCAB_SIZE, "bfloat16", 4, 64, "affine"):
            raise Refused(BLOCKED, "effective model configuration differs from the frozen workload")
        floating = {param.dtype for _, param in utils.tree_flatten(model.parameters())
                    if mx.issubdtype(param.dtype, mx.floating)}
        if floating != {mx.bfloat16}:
            raise Refused(BLOCKED, "loaded floating parameters are not uniformly BF16")
        mx.synchronize()
        read_trace, trace_status = trace_reader(library)
        for shape in SHAPES:
            tokens = prompt_ids(shape)
            prompt = mx.array(tokens, dtype=mx.int32)
            mx.eval(prompt)
            generate(mx, generation, model, prompt, WARMUP, chunk_size(arm))
            output, stamps, counts = generate(mx, generation, model, prompt, GENERATED, chunk_size(arm), read_trace)
            if stamps[0] <= 0 or any(b <= a for a, b in zip(stamps, stamps[1:])):
                raise Refused("internal_failure", "non-increasing token timestamps")
            emit(shape=shape, outcome="accepted", input_ids_digest=ids_digest(tokens),
                 output_ids=output, output_ids_digest=ids_digest(output), token_elapsed_ns=stamps,
                 peak_mlx_bytes=mx.get_peak_memory(),
                 trace={"status": trace_status, "deltas_including_lookahead_drain": counts})
    except (Exception, KeyboardInterrupt) as exc:
        if stage == BLOCKED and provenance is not None:
            emit(provenance=provenance)
        emit(shape=shape, **failure(exc, stage))


def worker_environment(arm):
    # Allowlist only the loader/ICD values supplied by the Nix wrapper; strip
    # caller MLX/Mesa/Vulkan tuning, layers, simulation, Python and service env.
    return {**{key: os.environ[key] for key in LOADER_ENV if key in os.environ},
            **COMMON_ENV, **ARMS[arm]}


def run_worker(script, model, vendor, arm):
    command = [sys.executable, "-I", str(script), "--worker", "--model", str(model),
               "--vendor-site", str(vendor), "--candidate", arm]
    data = bytearray()
    terminal = None
    deadline = time.monotonic() + WORKER_SECONDS
    try:
        with subprocess.Popen(command, env=worker_environment(arm), stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(child.stdout, selectors.EVENT_READ)
                    while time.monotonic() < deadline:
                        if not selector.select(max(0, deadline - time.monotonic())):
                            raise subprocess.TimeoutExpired(command, WORKER_SECONDS)
                        part = os.read(child.stdout.fileno(), 8192)
                        if not part:
                            child.wait(timeout=max(0, deadline - time.monotonic()))
                            break
                        data.extend(part)
                        if len(data) > OUTPUT_LIMIT:
                            raise Refused("internal_failure", "worker exceeded output byte limit")
                    else:
                        raise subprocess.TimeoutExpired(command, WORKER_SECONDS)
            finally:
                if child.poll() is None:
                    child.kill()
            if child.returncode:
                # A signal alone (including SIGKILL) is not evidence of OOM.
                terminal = failure(RuntimeError(f"worker exit {child.returncode}: {data[-768:].decode(errors='replace')}"),
                                   "internal_failure")
    except subprocess.TimeoutExpired:
        terminal = {"outcome": "timeout", "detail": "worker deadline exceeded; in-flight GPU state unknown"}
    except (Exception, KeyboardInterrupt) as exc:
        terminal = failure(exc, "internal_failure")
    try:
        records = [json.loads(line[len(WIRE):]) for line in data.split(b"\n")[:-1] if line.startswith(WIRE)]
        provenance = None
        measured = {}
        global_failure = None
        for record in records:
            if "provenance" in record and provenance is None and not measured and global_failure is None:
                provenance = record["provenance"]
            elif record.get("shape") in SHAPES and record["shape"] not in measured and provenance is not None:
                shape = record.pop("shape")
                if record["outcome"] == "accepted":
                    validate_sample(shape, record)
                measured[shape] = record
            elif record.get("shape", False) is None and record.get("outcome") not in (None, "accepted"):
                global_failure = {key: record[key] for key in ("outcome", "detail")}
            else:
                raise ValueError("unexpected worker message")
        # A crashed/poisoned invocation never publishes a successful result
        # for an unfinished shape; completed synchronized shapes are retained.
        pending = terminal or global_failure
        for shape in SHAPES:
            if shape not in measured:
                measured[shape] = pending or (
                    {"outcome": "cancelled", "detail": "earlier shape failed in the same worker"}
                    if any(row["outcome"] != "accepted" for row in measured.values()) else
                    {"outcome": "internal_failure", "detail": "worker did not return the planned shape"}
                )
        return provenance, measured, terminal
    except Exception as exc:
        problem = terminal or failure(exc, "internal_failure")
        return None, dict.fromkeys(SHAPES, problem), problem


def validate_sample(shape, sample):
    ids, stamps = sample["output_ids"], sample["token_elapsed_ns"]
    if (len(ids) != GENERATED or any(type(i) is not int or not 0 <= i < VOCAB_SIZE for i in ids)
            or sample["output_ids_digest"] != ids_digest(ids)
            or sample["input_ids_digest"] != ids_digest(prompt_ids(shape))
            or len(stamps) != GENERATED or any(type(t) is not int for t in stamps)
            or not 0 < stamps[0] < stamps[-1] <= WORKER_SECONDS * 10**9
            or any(a >= b for a, b in zip(stamps, stamps[1:]))):
        raise ValueError("malformed worker sample")
    sample["first_token_ns"] = stamps[0]
    sample["decode_ns_per_token"] = (stamps[-1] - stamps[0]) / (GENERATED - 1)
    sample["decode_tokens_per_second"] = 10**9 / sample["decode_ns_per_token"]


def evaluate(workers, candidate):
    """Compare only complete, provenance-matched workers with exact ID parity."""
    population = [row for trial in workers for row in trial["shapes"].values()]
    findings = {"planned": len(population)}
    complete = all(row["outcome"] == "accepted" for row in population) and all(
        trial["terminal_failure"] is None for trial in workers)
    observed = [trial["provenance"] for trial in workers if trial["provenance"] is not None]
    conflict = any(p != observed[0] for p in observed)
    matched = bool(workers) and len(observed) == len(workers) and not conflict
    parity, mismatches = {}, []
    for shape in SHAPES:
        baselines = [trial for trial in workers if trial["arm"] == "baseline"
                     and trial["shapes"][shape]["outcome"] == "accepted"]
        reference = baselines[0] if baselines else None
        shape_mismatches = 0
        for trial in workers:
            row = trial["shapes"][shape]
            row["consumer_outcome"] = row["outcome"]
            if row["outcome"] != "accepted" or reference is None:
                row["parity"] = "not_evaluated"
                continue
            if trial["provenance"] != reference["provenance"]:
                row["parity"] = "incomparable_provenance"
                row["consumer_outcome"] = "invalid"
                continue
            left, right = reference["shapes"][shape]["output_ids"], row["output_ids"]
            row["parity"] = "reference" if trial is reference else "matched" if left == right else "mismatch"
            if left != right:
                row["consumer_outcome"] = "invalid"
                index = next(i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1])
                mismatches.append({"shape": shape, "worker": trial["index"], "baseline_worker": reference["index"],
                                   "first_differing_index": index, "baseline_id": left[index], "observed_id": right[index]})
                shape_mismatches += 1
        parity[shape] = ("mismatch" if shape_mismatches else "not_evaluated" if not complete or not matched else
                         "reference_only" if len(workers) == 1 else "matched")
    findings["counts"] = dict(Counter(row["consumer_outcome"] for row in population))
    findings.update(parity=parity, mismatches=mismatches,
                    provenance_match="mismatch" if conflict else "matched" if matched else "incomplete",
                    comparisons={}, medians={})
    if mismatches:
        findings["decision"] = "disqualified_parity"
    elif not complete:
        findings["decision"] = "inconclusive_incomplete"
    elif not matched:
        findings["decision"] = "disqualified_provenance"
    elif candidate == "baseline":
        findings["decision"] = "baseline_measured"
    else:
        gains, regressions = [], []
        for shape in SHAPES:
            metrics = findings["comparisons"][shape] = {}
            for metric in ("first_token_ns", "decode_ns_per_token"):
                deltas, repeats = [], []
                for i in range(0, len(workers), 4):
                    a, b, c, d = [trial["shapes"][shape][metric] for trial in workers[i:i + 4]]
                    repeats.append(d - a)
                    deltas.append((a + d - b - c) / 2)
                noise = max(map(abs, repeats))
                gain = median(deltas) > noise and min(deltas) > 0
                regression = min(deltas) < -noise
                gains.append(gain)
                regressions.append(regression)
                metrics[metric] = {"baseline_repeat_deltas": repeats, "baseline_noise_max_abs_delta": noise,
                                   "paired_block_improvements": deltas, "median_improvement": median(deltas),
                                   "gain_above_noise": gain, "regression_beyond_noise": regression}
        findings["decision"] = ("disqualified_regression" if any(regressions) else
                                "gain_above_local_noise" if any(gains) else "no_gain_above_local_noise")
    if complete and matched and not mismatches:
        for arm in dict.fromkeys(trial["arm"] for trial in workers):
            findings["medians"][arm] = {
                n: {metric: median(trial["shapes"][n][metric] for trial in workers if trial["arm"] == arm)
                    for metric in ("first_token_ns", "decode_ns_per_token")}
                for n in SHAPES
            }
    return findings


def publish(out, inputs, results):
    for name, value in (("inputs.json", inputs), ("results.json", results)):
        (out / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    counts = ", ".join(f"{key}: {value}" for key, value in sorted(results["counts"].items()))
    lines = ["# MLX Vulkan benchmark", "", f"- Execution class: `{results['execution_class']}`",
             f"- Comparison kind: `{inputs['comparison_kind']}`",
             f"- Candidate: `{inputs['candidate']}`", f"- Decision: `{results['decision']}`",
             f"- Planned samples: {results['planned']} ({counts})",
             "- Fixed raw token IDs; tokenizer and chat template are bound but not executed.",
             "- TTFT and decode are host-monotonic, warmed single-request measurements, not kernel times.",
             "- Passive counters, when available, include the lookahead drain. Power/thermal telemetry was not collected.",
             "- No global default or kernel correctness admission is implied. RMSNorm also requires Compiler Lab's independent check.",
             "- COMPLETE means publication finished, not successful execution.", "",
             "| Input tokens | Exact output parity |", "| ---: | --- |"]
    lines.extend(f"| {shape} | {status} |" for shape, status in results["parity"].items())
    if results["medians"]:
        lines += ["", "| Arm | Input tokens | Median TTFT (ms) | Median decode (ms/token) |", "| --- | ---: | ---: | ---: |"]
        for arm, shapes in results["medians"].items():
            for shape, timing in shapes.items():
                lines.append(f"| {arm} | {shape} | {timing['first_token_ns'] / 1e6:.3f} | {timing['decode_ns_per_token'] / 1e6:.3f} |")
    if results["comparisons"]:
        lines += ["", "Positive improvements are faster. Noise is the largest absolute within-block baseline repeat delta.",
                  "", "| Input tokens | Metric | Median paired improvement | Baseline noise |",
                  "| ---: | --- | ---: | ---: |"]
        for shape, metrics in results["comparisons"].items():
            for metric, values in metrics.items():
                lines.append(f"| {shape} | {metric} | {values['median_improvement']:.1f} | {values['baseline_noise_max_abs_delta']:.1f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    names = ("inputs.json", "results.json", "summary.md")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / name)}  {name}\n" for name in names), encoding="ascii")
    (out / "COMPLETE").touch(exist_ok=False)


def benchmark(args):
    script = Path(__file__).resolve()
    model, vendor, out = args.model.resolve(), args.vendor_site.resolve(), args.out
    out.mkdir()  # No parents created, no existing run overwritten (including symlinks).
    schedule = ("baseline",) if args.candidate == "baseline" else ("baseline", args.candidate, args.candidate, "baseline")
    workers, observed = [], {}
    host = os.uname()
    inputs = {
        "candidate": args.candidate,
        "comparison_kind": ("baseline_only" if args.candidate == "baseline" else
                            "two_factor_interaction_after_single_factor_screening" if args.candidate == "decode-combined" else
                            "decode_interaction_with_smaller_prefill_chunk" if args.candidate == "decode-combined-1024" else
                            "single_factor"),
        "requested_execution_class": PHYSICAL,
        "requested_device": "Apple M2 Ultra (G14D), Honeykrisp, GPU 0",
        "host": {"os": host.sysname, "architecture": host.machine, "kernel_release": host.release, "kernel_build": host.version},
        "model": {"repository": MODEL, "revision": REVISION, "expected": {k: digest(v) for k, v in MODEL_SHA256.items()},
                  "observed": observed, "effective_weights": "model.safetensors, strict load without adapter/requantization"},
        "vendor_site": {"archive_digest": digest(VENDOR_ARCHIVE_SHA256), "manifest_digest": digest(VENDOR_MANIFEST_SHA256),
                        "source": "verified upstream v0.7.41 vendor wheels excluding MLX"},
        "script": {"name": script.name, "digest": digest(sha256(script))},
        "runtime_pin": {"release": RUNTIME_RELEASE, "revision": RUNTIME_REVISION, "mlx": MLX_VERSION, "mlx_lm": LM_VERSION},
        "command_with_path_aliases": ["mlx-omarchy", "-I", script.name, "--model", "<MODEL_DIR>", "--vendor-site",
                                      "<VENDOR_SITE>", "--out", "<NEW_DIR>", "--candidate", args.candidate, "--blocks", str(args.blocks)],
        "worker_command_with_path_aliases": [public_path(sys.executable), "-I", script.name, "--worker", "--model",
                                             "<MODEL_DIR>", "--vendor-site", "<VENDOR_SITE>", "--candidate", "<ARM>"],
        "worker_env": {"common": COMMON_ENV,
                       "loader": {k: [public_path(p) for p in os.environ[k].split(":")] for k in LOADER_ENV if k in os.environ},
                       "overrides": {arm: ARMS[arm] for arm in dict.fromkeys(schedule)}},
        "workload": {"batch": 1, "generated_tokens": GENERATED, "warmup_tokens_per_shape": WARMUP,
                     "prefill_chunk_by_arm": {arm: chunk_size(arm) for arm in dict.fromkeys(schedule)},
                     "precision": "BF16", "quantization": {"mode": "affine", "group_size": 64, "bits": 4},
                     "sampler": "greedy", "eos_truncation": False, "kv_quantization": None,
                     "stock_compile": "installed default (enabled in v0.7.41)", "stock_width_2560_apple_norm": "off on G14D",
                     "stock_qmm_geometry": "2x4 on G14D",
                     "model_loading_timed": False, "kv_state": "fresh per generation (including after warmup)",
                     "timing": "monotonic_ns before first generator advance to each scalar token; decode uses tokens 2–64; async lookahead drain excluded",
                     "ids_digest_encoding": "ASCII compact JSON integer array, no trailing newline",
                     "prompts": {n: {"ids": prompt_ids(n), "digest": ids_digest(prompt_ids(n))} for n in SHAPES}},
        "schedule": list(schedule) * args.blocks,
        "bounds": {"blocks": args.blocks, "worker_seconds": WORKER_SECONDS, "worker_output_bytes": OUTPUT_LIMIT,
                   "mlx_allocator_limit": "stock limit observed in worker provenance", "concurrent_workers": 1},
    }
    halted = None
    try:
        platform_gate()
        artifacts(model, vendor, observed)
    except (Exception, KeyboardInterrupt) as exc:
        halted = failure(exc, BLOCKED)
    for index, arm in enumerate(inputs["schedule"]):
        if halted is None:
            provenance, shapes, terminal = run_worker(script, model, vendor, arm)
            if terminal is not None:
                halted = {"outcome": "cancelled", "detail": f"not started after worker {index + 1} {terminal['outcome']}"}
            elif all(row["outcome"] in (UNAVAILABLE, BLOCKED) for row in shapes.values()):
                halted = shapes[SHAPES[0]]
        else:
            provenance, shapes, terminal = None, dict.fromkeys(SHAPES, halted), None
        workers.append({"index": index + 1, "block": index // len(schedule) + 1, "position": index % len(schedule) + 1,
                        "arm": arm, "provenance": provenance, "terminal_failure": terminal,
                        "shapes": {n: dict(row) for n, row in shapes.items()}})
    results = evaluate(workers, args.candidate)
    counts = results["counts"]
    results["execution_class"] = (BLOCKED if set(counts) == {BLOCKED} else
                                  PHYSICAL if any(trial["provenance"] for trial in workers) else UNAVAILABLE)
    inputs["execution_class"] = results["execution_class"]
    results["workers"] = workers
    publish(out, inputs, results)
    print(f"{results['execution_class']}: {results['decision']} ({counts.get('accepted', 0)}/{results['planned']} complete)")
    return int(results["decision"] in {"inconclusive_incomplete", "disqualified_parity", "disqualified_provenance"})


def self_test():
    # Test consumer-visible decisions without a platform gate or MLX imports.
    workers = []
    for index in range(12):
        arm = "rmsnorm" if index % 4 in (1, 2) else "baseline"
        workers.append({"index": index + 1, "arm": arm, "provenance": {"test": True}, "terminal_failure": None,
                        "shapes": {n: {"outcome": "accepted", "output_ids": [42] * GENERATED,
                                       "first_token_ns": 100 if arm == "baseline" else 50,
                                       "decode_ns_per_token": 10 if arm == "baseline" else 5} for n in SHAPES}})
    if evaluate(workers, "rmsnorm")["decision"] != "gain_above_local_noise":
        raise RuntimeError("positive comparison control failed")
    workers[1]["shapes"][512]["output_ids"][-1] = 43
    result = evaluate(workers, "rmsnorm")
    if result["decision"] != "disqualified_parity" or result["comparisons"] or result["parity"][512] != "mismatch":
        raise RuntimeError("faster mismatched output was not disqualified")
    print("Self-test passed: exact token parity disqualifies a faster candidate (no hardware executed).")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--vendor-site", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--candidate", choices=ARMS, default="baseline")
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.self_test:
        if any(value is not None for value in (args.model, args.vendor_site, args.out, args.blocks)) or args.worker:
            parser.error("--self-test is standalone")
        return self_test()
    if args.model is None or args.vendor_site is None:
        parser.error("--model and --vendor-site are required")
    if args.worker:
        if args.out is not None or args.blocks is not None:
            parser.error("invalid internal worker arguments")
        worker(args.model.resolve(), args.vendor_site.resolve(), args.candidate)
        return 0
    if args.out is None:
        parser.error("--out NEW_DIR is required")
    minimum = 1 if args.candidate == "baseline" else 3
    if args.blocks is None:
        args.blocks = minimum
    if not minimum <= args.blocks <= 5:
        parser.error(f"--blocks must be between {minimum} and 5 for {args.candidate}")
    try:
        return benchmark(args)
    except OSError as exc:
        parser.exit(1, safe_text(f"benchmark publication failed: {exc}") + "\n")


if __name__ == "__main__":
    sys.exit(main())
