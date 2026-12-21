#!/usr/bin/env python3
"""Measure file residency, prefix reuse, and local CPU placement on G14D."""

import argparse
import gc
import importlib
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from itertools import pairwise
from pathlib import Path
from statistics import median

# -I excludes the script directory; load only the explicitly adjacent adapter.
sys.path.insert(0, str(Path(__file__).resolve().parent))
bench = importlib.import_module("benchmark")

PREFIXES = (4096, 16384)
# 32 heads × 1024 float32 queries × 16384 keys reaches the driver's 2 GiB
# binding boundary. A 512-token chunk keeps that intermediate under the cap.
CHUNK = 512
TAIL = 32
GENERATED = 32
HITS_PER_WORKER = 8
SUSTAINED_HITS = 24
PLACEMENT_ORDER = ("default", "performance", "performance", "default",
                   "performance", "default", "default", "performance")
WIRE = b"MLX_RESIDENCY "
VK_DISPATCHES = bench.TRACES.index("vk_compute_dispatches")


def require(ok, detail, outcome="invalid"):
    if not ok:
        raise bench.Refused(outcome, detail)


def affinity(arm):
    allowed = os.sched_getaffinity(0)
    policies = []
    root = Path("/sys/devices/system/cpu/cpufreq")
    for path in sorted(root.glob("policy*")):
        khz = int((path / "cpuinfo_max_freq").read_text())
        cpus = {int(cpu) for cpu in (path / "related_cpus").read_text().split()} & allowed
        if cpus:
            policies.append((khz, cpus))
    if arm == "performance":
        require(len({khz for khz, _ in policies}) >= 2,
                "cannot infer two cpufreq classes from the allowed CPUs", "unsupported")
        fastest = max(khz for khz, _ in policies)
        mask = set().union(*(cpus for khz, cpus in policies if khz == fastest))
        require(mask and mask < allowed, "performance mask is not a proper subset", "unsupported")
        os.sched_setaffinity(0, mask)
        require(os.sched_getaffinity(0) == mask, "worker did not obtain the requested CPU mask")
    return {"arm": arm, "allowed_before": sorted(allowed), "effective": sorted(os.sched_getaffinity(0)),
            "policies": [{"max_khz": khz, "cpus": sorted(cpus)} for khz, cpus in policies]}


def read_bytes():
    lines = Path("/proc/self/io").read_text().splitlines()
    return int(next(line.split()[1] for line in lines if line.startswith("read_bytes:")))


def cold_warm(mx, load, path):
    weights = path / "model.safetensors"
    size = weights.stat().st_size
    trials = []
    for block in range(1, 4):
        for cold in (True, False):
            exception = None
            if cold:
                try:
                    with weights.open("rb") as stream:
                        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError as exc:
                    exception = type(exc).__name__
            before = read_bytes()
            start = time.monotonic_ns()
            model, _ = load(path, lazy=False, strict=True)
            mx.synchronize()
            elapsed = time.monotonic_ns() - start
            disk = read_bytes() - before
            observed = "cold" if disk >= size * 0.9 else "warm" if disk <= 1 << 20 else "partial"
            wanted = "cold" if cold else "warm"
            trials.append({"block": block, "requested": wanted, "observed": observed, "bytes_from_storage": disk,
                           "load_ns": elapsed, "advice_error": exception,
                           "outcome": "accepted" if wanted == observed else "invalid"})
            del model
            gc.collect()
            mx.clear_cache()
    return trials


def tokens(prefix_len, suffix_index):
    prefix = bench.prompt_ids(prefix_len)
    tail = [256 + ((3217 * k + 1531 * (1 + suffix_index) + 7) % 8192) for k in range(TAIL)]
    return prefix, tail


def offsets(cache, expected):
    require(len(cache) == 36 and all(c.offset == expected and c.is_trimmable() for c in cache),
            f"wrong or non-trimmable per-layer KV offsets (expected {expected})")


def request(mx, generation, model, ids, cache, prefix_len, trace, reused):
    prompt = mx.array(ids, dtype=mx.int32)
    mx.eval(prompt)
    mx.synchronize(generation.generation_stream)
    mx.reset_peak_memory()
    before = trace() if trace else None
    ready = None
    start = time.monotonic_ns()

    def progress(done, _total):
        nonlocal ready
        if not reused and done == prefix_len:
            ready = time.monotonic_ns() - start

    times, output = [], []
    for token, _ in generation.generate_step(prompt, model, max_tokens=GENERATED, prefill_step_size=CHUNK,
                                              prompt_cache=cache, prompt_progress_callback=progress):
        times.append(time.monotonic_ns() - start)
        output.append(token)
    mx.synchronize(generation.generation_stream)
    require(len(output) == GENERATED and all(type(x) is int and 0 <= x < bench.VOCAB_SIZE for x in output),
            "pinned generation did not return 32 valid tokens")
    require(times[0] > 0 and all(b > a for a, b in pairwise(times)), "invalid token timestamps")
    if not reused:
        require(ready is not None, "aligned prefix progress callback was not observed")
    dispatches = trace()[VK_DISPATCHES] - before[VK_DISPATCHES] if trace else None
    require(dispatches is None or dispatches > 0, "no Vulkan compute dispatches observed", bench.UNAVAILABLE)
    return {"output_ids": output, "output_digest": bench.ids_digest(output), "token_ns": times,
            "first_token_ns": times[0], "decode_ns_per_token": (times[-1] - times[0]) / (GENERATED - 1),
            "prefix_build_ns": ready, "mlx_peak_bytes": mx.get_peak_memory(), "vk_compute_dispatches": dispatches}


def compare_shape(mx, generation, model, cache_api, prefix_len, hit_count, mode, trace):
    references, hits = [], []
    prefix, _ = tokens(prefix_len, 0)
    retained = None
    for suffix in range(2 if mode == "residency" else 1):
        _, tail = tokens(prefix_len, suffix)
        cache = cache_api.make_prompt_cache(model)
        offsets(cache, 0)
        row = request(mx, generation, model, prefix + tail, cache, prefix_len, trace, False)
        references.append({**row, "suffix": suffix, "input_digest": bench.ids_digest(prefix + tail)})
        offsets(cache, prefix_len + TAIL + GENERATED)
        require(cache_api.trim_prompt_cache(cache, TAIL + GENERATED) == TAIL + GENERATED, "full input trim failed")
        offsets(cache, prefix_len)
        if suffix == 0:
            retained = cache
        del cache
    logical_bytes = sum(array.nbytes for layer in retained for array in layer.state)
    for i in range(hit_count):
        suffix = i % 2
        _, tail = tokens(prefix_len, suffix)
        offsets(retained, prefix_len)
        row = request(mx, generation, model, tail, retained, prefix_len, trace, True)
        offsets(retained, prefix_len + TAIL + GENERATED)
        require(cache_api.trim_prompt_cache(retained, TAIL + GENERATED) == TAIL + GENERATED, "reuse trim failed")
        offsets(retained, prefix_len)
        hits.append({**row, "suffix": suffix, "input_digest": bench.ids_digest(prefix + tail),
                     "offset_before": prefix_len, "offset_after_trim": prefix_len,
                     "allocated_kv_bytes_after": sum(layer.nbytes for layer in retained)})
    return {"prefix_tokens": prefix_len, "logical_kv_bytes": logical_bytes, "uncached": references, "hits": hits}


def worker(args):
    # Both pipes are regular files bounded even if a library emits unexpected diagnostics.
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    require(os.geteuid() != 0, "use an unprivileged GPU worker", bench.UNAVAILABLE)
    placement = affinity(args.worker)
    mx, library, provenance = bench.runtime()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.vendor_site))
    lm = importlib.import_module("mlx_lm")
    require(lm.__version__ == bench.LM_VERSION and Path(lm.__file__).resolve().is_relative_to(args.vendor_site),
            "MLX-LM did not load from the pinned vendor snapshot", bench.BLOCKED)
    load = importlib.import_module("mlx_lm.utils").load_model
    generation = importlib.import_module("mlx_lm.generate")
    cache_api = importlib.import_module("mlx_lm.models.cache")
    trace, trace_status = bench.trace_reader(library)
    result = {"provenance": provenance, "trace_status": trace_status, "placement": placement, "loads": [],
              "shapes": [], "mlx_allocator_limit_bytes": mx.get_memory_limit()}
    try:
        if args.suite == "residency":
            result["loads"] = cold_warm(mx, load, args.model)
        model, config = load(args.model, strict=True, lazy=False)
        require(config["model_type"] == "qwen3" and config["quantization"] == {"bits": 4, "group_size": 64},
                "effective checkpoint profile differs", bench.BLOCKED)
        # Initialize the backend and the length-1024 prefill kernels outside timed requests.
        list(generation.generate_step(mx.array(bench.prompt_ids(CHUNK + 1)), model, max_tokens=2,
                                      prefill_step_size=CHUNK))
        mx.synchronize(generation.generation_stream)
        lengths = PREFIXES if args.suite == "residency" else PREFIXES[:1]
        for length in lengths:
            hits = SUSTAINED_HITS if args.suite == "residency" and length == PREFIXES[0] else HITS_PER_WORKER
            result["shapes"].append(compare_shape(mx, generation, model, cache_api, length, hits, args.suite, trace))
            mx.clear_cache()
        result["outcome"] = "accepted"
    except (RuntimeError, OSError, MemoryError, ValueError, bench.Refused) as exc:
        result.update(bench.failure(exc, "internal_failure"))
    return result


def one_worker(args, arm):
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", arm, "--suite", args.suite,
           "--model", str(args.model), "--vendor-site", str(args.vendor_site)]
    env = bench.worker_environment("qmm-2x16")
    env.update({key: os.environ[key] for key in ("HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR") if key in os.environ})
    try:
        with tempfile.TemporaryFile() as output:
            proc = subprocess.run(cmd, env=env, stdout=output, stderr=output, stdin=subprocess.DEVNULL,
                                  timeout=420 if args.suite == "residency" else 65, check=False)
            output.seek(0)
            data = output.read((1 << 20) + 1)
        records = [line[len(WIRE):] for line in data.splitlines() if line.startswith(WIRE)]
        if proc.returncode == 0 and len(records) == 1 and len(data) <= 1 << 20:
            return json.loads(records[0])
        return {"outcome": "internal_failure", "detail": f"worker exit {proc.returncode}: "
                + bench.safe_text(data[-500:].decode(errors="replace"))}
    except subprocess.TimeoutExpired:
        return {"outcome": "timeout", "detail": "worker deadline exceeded; device state not inferred"}


def percentile(values, q):
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]


def judge(workers, suite, references):
    complete = all(w["outcome"] == "accepted" for w in workers)
    matched = complete and all(w["provenance"] == workers[0]["provenance"] for w in workers)
    identities = {} if references is None else {
        (shape["prefix_tokens"], r["suffix"]): r["output_ids"]
        for shape in references["workers"][0]["shapes"] for r in shape["uncached"]}
    if suite == "residency" and workers[0].get("shapes"):
        identities = {(shape["prefix_tokens"], r["suffix"]): r["output_ids"]
                      for shape in workers[0]["shapes"] for r in shape["uncached"]}
    mismatches = []
    for w in workers:
        for shape in w.get("shapes", []):
            n = shape["prefix_tokens"]
            for kind in ("uncached", "hits"):
                for i, row in enumerate(shape[kind]):
                    row["parity"] = row["output_ids"] == identities.get((n, row["suffix"]))
                    if not row["parity"]:
                        mismatches.append({"worker": w["index"], "prefix": n, "kind": kind, "row": i})
    result = {"suite": suite, "workers": workers, "cohort_match": matched, "mismatches": mismatches,
              "status": "accepted" if matched and not mismatches else "invalid"}
    if result["status"] == "accepted" and suite == "placement":
        hit = [w["shapes"][0]["hits"] for w in workers]
        metrics = {}
        for arm in set(PLACEMENT_ORDER):
            pos = [i for i, a in enumerate(PLACEMENT_ORDER) if a == arm]
            cold_kv = [workers[i]["shapes"][0]["uncached"][0]["first_token_ns"] for i in pos]
            requests = [r for i in pos for r in hit[i]]
            metrics[arm] = {"resident_uncached_ttft_median_ns": median(cold_kv),
                            "hit_ttft_median_ns": median(r["first_token_ns"] for r in requests),
                            "hit_ttft_p95_ns": percentile([r["first_token_ns"] for r in requests], .95),
                            "decode_median_ns_per_token": median(r["decode_ns_per_token"] for r in requests)}
        improvements = []
        for start in (0, 4):
            by_arm = {a: median(r["first_token_ns"] for i in range(start, start + 4) if PLACEMENT_ORDER[i] == a
                                for r in hit[i]) for a in metrics}
            improvements.append(1 - by_arm["performance"] / by_arm["default"])
        a, b = (metrics[key] for key in ("default", "performance"))
        retained = min(improvements) >= .05 and all(b[key] <= a[key] * 1.02 for key in (
            "resident_uncached_ttft_median_ns", "hit_ttft_p95_ns", "decode_median_ns_per_token"))
        result.update(placement_metrics=metrics, placement_block_hit_ttft_gains=improvements,
                      placement_decision="performance_affinity" if retained else "keep_default")
    return result


def publish(args, inputs, result):
    out = args.out
    for name, value in (("inputs.json", inputs), ("results.json", result)):
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n")
    message = f"{args.suite}: {result['status']}; {len(result['mismatches'])} token-ID mismatches"
    if "placement_decision" in result:
        message += f"; {result['placement_decision']}"
    (out / "summary.md").write_text(f"# {message}\n\nPhysical G14D experiment, no CPU/GPU power or thermal telemetry.\n")
    (out / "SHA256SUMS").write_text("".join(f"{bench.sha256(out / f)}  {f}\n"
                                          for f in ("inputs.json", "results.json", "summary.md")))
    (out / "COMPLETE").touch(exist_ok=False)
    print(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--vendor-site", type=Path, required=True)
    p.add_argument("--suite", choices=("residency", "placement"), required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--reference", type=Path, help="accepted residency bundle, required for placement")
    p.add_argument("--worker", choices=("default", "performance"), help=argparse.SUPPRESS)
    args = p.parse_args()
    args.model, args.vendor_site = args.model.resolve(), args.vendor_site.resolve()
    if args.worker:
        try:
            result = worker(args)
        except (RuntimeError, OSError, MemoryError, ValueError, bench.Refused) as exc:
            result = bench.failure(exc, "internal_failure")
        print(WIRE.decode() + json.dumps(result, allow_nan=False), flush=True)
        return 0
    if args.out is None or (args.suite == "placement") != (args.reference is not None):
        p.error("--out NEW_DIR is required; --reference RESIDENCY_BUNDLE only for placement")
    args.out.mkdir()
    schedule = ("default",) if args.suite == "residency" else PLACEMENT_ORDER
    observed = {}
    inputs = {"execution_class": bench.PHYSICAL, "model": bench.MODEL, "revision": bench.REVISION,
              "model_and_vendor_digests": observed, "schedule": schedule,
              "scripts": {f: bench.digest(bench.sha256(Path(__file__).with_name(f))) for f in ("residency.py", "benchmark.py")},
              "prefix_lengths": PREFIXES, "prefill_step": CHUNK, "output_count": GENERATED,
              "suffixes": [tokens(0, n)[1] for n in (0, 1)], "prefix_digests": {n: bench.ids_digest(tokens(n, 0)[0]) for n in PREFIXES},
              "cold_load_storage_gate": "at least 90% of the model shard in process read_bytes; warm at most 1 MiB",
              "placement_gate": "at least 5% median cached TTFT gain in each block, exact ID parity, no over-2% regression in p95 cached TTFT, median uncached TTFT or decode"}
    references, workers = None, []
    try:
        bench.platform_gate()
        require(os.environ.get("MLX_OMARCHY_QMM_GEOM") == "2x16", "use the admitted tuned wrapper", bench.UNAVAILABLE)
        bench.artifacts(args.model, args.vendor_site, observed)
        if args.reference:
            require((args.reference / "COMPLETE").is_file(), "reference bundle not complete", bench.BLOCKED)
            reference_path = args.reference / "results.json"
            references = json.loads(reference_path.read_text())
            require(references["status"] == "accepted" and references["suite"] == "residency",
                    "reference not an accepted residency result", bench.BLOCKED)
            inputs["reference_digest"] = bench.digest(bench.sha256(reference_path))
        for i, arm in enumerate(schedule, 1):
            row = one_worker(args, arm) if not workers or all(w["outcome"] == "accepted" for w in workers) else {
                "outcome": "cancelled", "detail": "earlier worker failed"}
            workers.append({**row, "index": i, "requested_placement": arm})
    except (OSError, ValueError, KeyError, bench.Refused) as exc:
        workers.extend({**bench.failure(exc, bench.BLOCKED), "index": i, "requested_placement": arm}
                       for i, arm in enumerate(schedule, 1) if i > len(workers))
    result = judge(workers, args.suite, references)
    if references is not None and result["status"] == "accepted" and workers[0]["provenance"] != references["workers"][0]["provenance"]:
        result.update(status="invalid", placement_decision="incomparable_reference_runtime")
    publish(args, inputs, result)
    return int(result["status"] != "accepted")


if __name__ == "__main__":
    sys.exit(main())
