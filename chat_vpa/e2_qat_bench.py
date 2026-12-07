#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_bench.py -- E2 Track 2's local benchmark (``docs/e2_qat.md``, Section 6.7, P1): plain decoding and speculative
decoding with MTP drafters in ``llama-server`` on the author's own machine (macOS with Metal, a PC with CUDA or
Vulkan), with the server's cells' settings. One file, Python's standard library only: it is copied into Stage 2's
bundle and runs without this repository.

    python3 e2_qat_bench.py --bin llama.cpp/build/bin --target files/custom-Q4_0.gguf \\
        --drafter seq2=files/seq2-T5.gguf --drafter qat=files/qat-T5.gguf --g 1 2 3 \\
        --prompts bench-prompts.jsonl --out custom.json

**A configuration** is one ``llama-server`` (``e2_qat_engine``'s flags: one slot, no prompt cache, no context
checkpoints, no automatic fitting, flash attention off unless ``--fa on``, metrics on, every layer on the GPU with
``--ngl``; a drafter with ``--spec-type draft-mtp`` at a fixed G, its layers on the GPU too). **A request** is a
greedy completion of a prompt given as token ids (the bundle's prompts are the chat template's ids), ``--n-predict``
new tokens, the prompt cache off. The configurations run in this order: plain, every drafter at every G, plain again;
one warm-up request each. **The numbers** are the cells': a rate is tokens after the first over their milliseconds
(ratios of sums over the prompts), a speed-up is a configuration's rate over the first plain run's with a paired
bootstrap over prompts (2,000 resamples, seed 0, the 2.5% and 97.5% quantiles), tokens per cycle are 1 + accepted
drafts / verification steps (the server's own counters), and exactness is token identity with the first plain run.
They describe this machine and this build only (speculative decoding here is not lossless: Stage 0's K0-3).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import random
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

RESAMPLES = 2_000
METRIC = re.compile(r"^(?:llamacpp:)?(?P<name>[a-z_]+)(?:\{[^}]*\})?\s+(?P<value>[-+0-9.eE]+)$")


def server_binary(bin_dir: str | Path) -> Path:
    """``llama-server`` (``llama-server.exe`` on Windows) in ``bin_dir``."""
    for name in ("llama-server", "llama-server.exe"):
        path = Path(bin_dir) / name
        if path.exists():
            return path
    raise SystemExit(f"no llama-server in {bin_dir}: build it (see README.md) or pass --bin")


def server_command(binary: str | Path, target: str, port: int, drafter: str | None = None, g: int = 0,
                   context: int = 4_096, ngl: int = 999, fa: str = "off", threads: int | None = None,
                   extra: Sequence[str] = ()) -> list[str]:
    """The server's command line for one configuration (module docstring)."""
    args = [str(binary), "-m", target, "-c", str(context), "-np", "1", "-cram", "0", "-ctxcp", "0", "-fit", "off",
            "-fa", fa, "--metrics", "--host", "127.0.0.1", "--port", str(port), "-ngl", str(ngl)]
    if threads:
        args += ["-t", str(threads), "-tb", str(threads)]
    if drafter is not None:
        args += ["-md", drafter, "--spec-type", "draft-mtp", "--spec-draft-n-max", str(g), "--spec-draft-n-min", "0",
                 "--spec-draft-p-min", "0", "--spec-draft-ngl", "all" if ngl else "0"]
    return args + list(extra)


def request_body(ids: Sequence[int], n_predict: int) -> dict[str, Any]:
    return {"prompt": [int(t) for t in ids], "n_predict": int(n_predict), "temperature": 0.0, "top_k": 1,
            "samplers": ["top_k"], "cache_prompt": False, "return_tokens": True, "seed": 0, "stream": False,
            "n_probs": 0}


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        match = METRIC.match(line.strip())
        if match and "{" not in line:
            out[match.group("name")] = float(match.group("value"))
    return out


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Server:
    """A running ``llama-server`` (a context manager)."""

    def __init__(self, command: list[str], port: int, log: Path, timeout: float = 600.0) -> None:
        self.command, self.port, self.log, self.timeout = command, port, Path(log), timeout
        self.url = f"http://127.0.0.1:{port}"
        self.process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Server:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        binary_dir = str(Path(self.command[0]).parent)
        for key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            env[key] = binary_dir + (os.pathsep + env[key] if env.get(key) else "")
        kwargs: dict[str, Any] = {"start_new_session": True} if os.name != "nt" else \
            {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        with open(self.log, "wb") as console:
            self.process = subprocess.Popen(self.command, stdout=console, stderr=subprocess.STDOUT, env=env, **kwargs)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.process.returncode}:\n{self.tail()}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as response:
                    if response.status == 200:
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(0.5)
        self.__exit__()
        raise TimeoutError(f"llama-server did not become healthy:\n{self.tail()}")

    def __exit__(self, *_: Any) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        if os.name != "nt":
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGTERM)
        else:
            self.process.terminate()
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=30)

    def tail(self, lines: int = 30) -> str:
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-lines:]) if self.log.exists() else ""

    def metrics(self) -> dict[str, float]:
        with urllib.request.urlopen(self.url + "/metrics", timeout=60) as response:
            return parse_metrics(response.read().decode("utf-8", errors="replace"))

    def complete(self, ids: Sequence[int], n_predict: int) -> dict[str, Any]:
        before = self.metrics()
        request = urllib.request.Request(self.url + "/completion", data=json.dumps(request_body(ids, n_predict))
                                         .encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3_600) as response:
            reply = json.loads(response.read().decode("utf-8"))
        after = self.metrics()
        timings = reply.get("timings", {})
        return {"tokens": [int(t) for t in reply.get("tokens", [])], "stop_type": reply.get("stop_type"),
                "predicted_n": int(timings.get("predicted_n", 0)),
                "predicted_ms": float(timings.get("predicted_ms", 0.0)),
                "prompt_ms": float(timings.get("prompt_ms", 0.0)), "draft_n": int(timings.get("draft_n", 0)),
                "draft_accepted": int(timings.get("draft_n_accepted", 0)),
                "verify_steps": int(after.get("spec_decode_num_drafts_total", 0)
                                    - before.get("spec_decode_num_drafts_total", 0))}


# ---------------------------------------------------------------------------------------------
# The numbers
# ---------------------------------------------------------------------------------------------

def _tokens(r: dict[str, Any]) -> int:
    return max(int(r["predicted_n"]) - 1, 0)


def rate(records: Sequence[dict[str, Any]]) -> float | None:
    ms = sum(float(r["predicted_ms"]) for r in records)
    return sum(_tokens(r) for r in records) / ms * 1000.0 if ms > 0 else None


def paired_speedup(cell: Sequence[dict[str, Any]], plain: Sequence[dict[str, Any]], resamples: int = RESAMPLES,
                   seed: int = 0) -> dict[str, float] | None:
    """The cell's rate over plain decoding's on their common prompts, with a paired bootstrap over prompts."""
    reference = {r["id"]: r for r in plain}
    pairs = [(r, reference[r["id"]]) for r in cell if r["id"] in reference]
    if not pairs:
        return None

    def ratio(chosen: Sequence[int]) -> float | None:
        ta = sum(_tokens(pairs[i][0]) for i in chosen)
        ma = sum(float(pairs[i][0]["predicted_ms"]) for i in chosen)
        tb = sum(_tokens(pairs[i][1]) for i in chosen)
        mb = sum(float(pairs[i][1]["predicted_ms"]) for i in chosen)
        return (ta / ma) / (tb / mb) if ma > 0 and mb > 0 and tb > 0 else None

    point = ratio(range(len(pairs)))
    rng = random.Random(seed)
    draws = sorted(x for x in (ratio([rng.randrange(len(pairs)) for _ in pairs]) for _ in range(resamples))
                   if x is not None)
    if point is None or not draws:
        return None
    return {"point": point, "low": draws[int(0.025 * (len(draws) - 1))], "high": draws[int(0.975 * (len(draws) - 1))],
            "prompts": len(pairs)}


def summarize(configs: dict[str, list[dict[str, Any]]], reference: str = "plain-1") -> dict[str, Any]:
    plain = configs.get(reference) or []
    out: dict[str, Any] = {}
    for name, records in configs.items():
        steps = sum(int(r["verify_steps"]) for r in records)
        accepted = sum(int(r["draft_accepted"]) for r in records)
        ref = {r["id"]: r["tokens"] for r in plain}
        identical = sum(1 for r in records if r["id"] in ref and r["tokens"] == ref[r["id"]])
        out[name] = {"prompts": len(records), "rate": rate(records),
                     "speedup": None if name == reference else paired_speedup(records, plain),
                     "tokens_per_cycle": 1.0 + accepted / steps if steps else None,
                     "accepted_per_step": accepted / steps if steps else None,
                     "identical_to_plain": identical}
    return out


def table(summary: dict[str, Any]) -> str:
    lines = [f"{'configuration':<16} {'tok/s':>8} {'speed-up [95% interval]':>28} {'tokens/cycle':>13} "
             f"{'identical':>10}"]
    for name, s in summary.items():
        speed = s["speedup"]
        interval = f"{speed['point']:.3f} [{speed['low']:.3f}, {speed['high']:.3f}]" if speed else "--"
        tpc = f"{s['tokens_per_cycle']:.3f}" if s["tokens_per_cycle"] else "--"
        r = f"{s['rate']:.1f}" if s["rate"] else "--"
        lines.append(f"{name:<16} {r:>8} {interval:>28} {tpc:>13} {s['identical_to_plain']:>5}/{s['prompts']:<4}")
    return "\n".join(lines)


def read_prompts(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def plan(drafters: dict[str, str], lengths: Sequence[int]) -> list[tuple[str, str | None, int]]:
    """The configurations in their order: plain, every drafter at every G, plain again."""
    return [("plain-1", None, 0)] + [(f"{name}-g{g}", path, g) for name, path in drafters.items()
                                     for g in lengths] + [("plain-2", None, 0)]


def _machine() -> dict[str, Any]:
    return {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "python": platform.python_version(), "node": platform.node()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Track 2's local benchmark (llama-server, MTP drafters)",
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bin", required=True, help="the directory of llama-server")
    p.add_argument("--target", required=True)
    p.add_argument("--drafter", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--g", type=int, nargs="+", default=[2])
    p.add_argument("--prompts", required=True)
    p.add_argument("--n-predict", type=int, default=512)
    p.add_argument("--context", type=int, default=4_096)
    p.add_argument("--ngl", type=int, default=999, help="layers on the GPU (0: the CPU only)")
    p.add_argument("--fa", choices=("off", "on"), default="off")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    drafters = {}
    for item in args.drafter:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--drafter takes NAME=FILE, not {item!r}")
        drafters[name] = path
    binary = server_binary(args.bin)
    rows = read_prompts(args.prompts, args.limit)
    out = Path(args.out)
    logs = out.with_suffix(".logs")
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=False, timeout=120)
    results: dict[str, Any] = {"machine": _machine(), "llama_server": (version.stdout + version.stderr).strip(),
                               "settings": {k: v for k, v in vars(args).items()}, "configs": {}}
    for name, drafter, g in plan(drafters, args.g):
        port = _free_port()
        command = server_command(binary, args.target, port, drafter, g, args.context, args.ngl, args.fa, args.threads)
        print(f"{name}: {len(rows)} prompts", file=sys.stderr, flush=True)
        records = []
        with Server(command, port, logs / f"{name}.log") as server:
            server.complete(rows[0]["ids"], 16)
            for i, row in enumerate(rows):
                records.append({"id": row["id"], "subset": row.get("subset"),
                                **server.complete(row["ids"], args.n_predict)})
                if (i + 1) % 16 == 0:
                    print(f"  {i + 1}/{len(rows)}", file=sys.stderr, flush=True)
        results["configs"][name] = records
        out.write_text(json.dumps(results, indent=1))
    results["summary"] = summarize(results["configs"])
    out.write_text(json.dumps(results, indent=1))
    print(table(results["summary"]))
    print(f"\n{out}: every record and the summary (rates measured on this machine only; not lossless)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
