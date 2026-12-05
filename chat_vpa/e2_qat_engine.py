# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_engine.py -- llama.cpp's server as E2 Track 2's engine (``docs/e2_qat.md``, Section 4): one server per
cell of Stage 0's plan, a prompt at a time, and what the engine itself counts.

**A cell** is one server process: one target file, optionally one drafter file with ``--spec-type draft-mtp`` at a
fixed draft length G (``--spec-draft-n-max G --spec-draft-n-min 0 --spec-draft-p-min 0``: every cycle drafts G
tokens, as E1's arms did), optionally synthetic acceptance (``--spec-synth-rates``: every draft accepted, or none,
to time a cycle whatever the drafter's choices). The server runs one slot, no prompt cache (``-cram 0``), no
context checkpoints (``-ctxcp 0``), no automatic fitting (``-fit off``), flash attention off (``-fa off``: with it
on, the CPU build's greedy output of a prompt depends on the requests the server served before it, measured on
the dry run's stand-ins; ``docs/e2_qat.md``, Section 4.1), Prometheus metrics on and the log at trace level
(``-lv 4``), which is where llama.cpp prints its drafter's statistics.

**A request** is ``POST /completion`` with the prompt as token ids (E1's ``chat_ids``: one user turn, thinking
off), ``n_predict`` new tokens, greedy decoding (``samplers: ["top_k"]``, ``top_k: 1``, which llama.cpp turns into
its greedy sampler), ``cache_prompt: false`` and ``return_tokens: true``. The record of a request holds:

- from the response: the generated tokens (the stop token included when one ended the response), the stop type,
  ``predicted_n`` (tokens generated, the first from the prompt's logits) and ``predicted_ms`` (from the first
  token to the last), ``draft_n`` and ``draft_n_accepted``;
- from ``/metrics``, read before and after: the verification steps (``spec_decode_num_drafts_total``) and the
  accepted drafts per position;
- from the log's ``statistics draft-mtp`` line, read before and after: the drafter's own time
  (``dur(b,g,a)``'s g: the ``draft()`` calls, which run the drafter G times each) and its calls and tokens.

Nothing here reads a rule; ``e2_qat_stage0`` does.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Server", "ServerConfig", "command", "parse_metrics", "parse_statistics", "request_body", "run_cell"]

HEALTH_TIMEOUT = 600.0               # seconds for a server to load its models
REQUEST_TIMEOUT = 1_800.0            # seconds for one request
STATISTICS = re.compile(
    r"statistics\s+(?P<kind>[\w-]+): #calls\(b,g,a\) =\s*(?P<begin>\d+)\s+(?P<draft>\d+)\s+(?P<accept>\d+), "
    r"#gen drafts =\s*(?P<gen_drafts>\d+), #acc drafts =\s*(?P<acc_drafts>\d+), #gen tokens =\s*(?P<gen_tokens>\d+), "
    r"#acc tokens =\s*(?P<acc_tokens>\d+).*?dur\(b,g,a\) =\s*(?P<t_begin>[\d.]+),\s*(?P<t_draft>[\d.]+),"
    r"\s*(?P<t_accept>[\d.]+) ms")
METRIC = re.compile(r'^llamacpp:(?P<name>[a-z_]+)(?:\{position="(?P<position>\d+)"\})?\s+(?P<value>\S+)$')


@dataclass(frozen=True)
class ServerConfig:
    """One server: the binary's directory, the files, and how it runs."""

    binary_dir: str
    target: str
    drafter: str | None = None
    g: int = 0                               # draft length; 0 without a drafter
    synth: str | None = None                 # None, "accept" (every draft) or "reject" (none)
    gpu: bool = False
    threads: int | None = None
    context: int = 4_096                     # the whole context; each of ``parallel`` slots gets context / parallel
    extra: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    parallel: int = 1                        # slots served at once (the rollouts of Stage 1; every cell: 1)
    log_level: int = 4                       # 4, trace: where the drafter's statistics are printed

    def __post_init__(self) -> None:
        if self.parallel < 1:
            raise ValueError("parallel must be at least 1")
        if (self.drafter is None) != (self.g == 0):
            raise ValueError("a drafter needs a draft length G >= 1, and G needs a drafter")
        if self.synth not in (None, "accept", "reject"):
            raise ValueError(f"synth must be None, 'accept' or 'reject', not {self.synth!r}")
        if self.synth is not None and self.drafter is None:
            raise ValueError("synthetic acceptance needs a drafter")


def command(config: ServerConfig, port: int, log: Path, host: str = "127.0.0.1") -> list[str]:
    """The server's command line for ``config`` (module docstring)."""
    args = [str(Path(config.binary_dir) / "llama-server"), "-m", config.target, "-c", str(config.context),
            "-np", str(config.parallel), "-cram", "0", "-ctxcp", "0", "-fit", "off", "-fa", "off", "--metrics",
            "-lv", str(config.log_level),
            "--host", host, "--port", str(port), "--log-file", str(log)]
    if config.gpu:
        args += ["-ngl", "999"]
    if config.threads:
        args += ["-t", str(config.threads), "-tb", str(config.threads)]
    if config.drafter is not None:
        args += ["-md", config.drafter, "--spec-type", "draft-mtp", "--spec-draft-n-max", str(config.g),
                 "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
        if config.gpu:
            args += ["--spec-draft-ngl", "all"]
        if config.synth is not None:
            rate = "1" if config.synth == "accept" else "0"
            args += ["--spec-synth-rates", ",".join([rate] * config.g)]
    return args + list(config.extra)


def request_body(ids: Sequence[int], n_predict: int) -> dict[str, Any]:
    """One greedy completion of a tokenised prompt (module docstring)."""
    return {"prompt": [int(t) for t in ids], "n_predict": int(n_predict), "temperature": 0.0, "top_k": 1,
            "samplers": ["top_k"], "cache_prompt": False, "return_tokens": True, "seed": 0, "stream": False,
            "n_probs": 0}


def parse_metrics(text: str) -> dict[str, Any]:
    """The server's Prometheus text as numbers; the per-position counter as a list by position."""
    out: dict[str, Any] = {}
    positions: dict[int, float] = {}
    for line in text.splitlines():
        match = METRIC.match(line.strip())
        if not match:
            continue
        value = float(match.group("value"))
        if match.group("position") is not None:
            positions[int(match.group("position"))] = value
        else:
            out[match.group("name")] = value
    out["accepted_per_position"] = [positions[i] for i in sorted(positions)]
    return out


def parse_statistics(text: str, kind: str = "draft-mtp") -> list[dict[str, float]]:
    """Every ``statistics <kind>`` line of a server log, in order (each is cumulative since the server started)."""
    out = []
    for match in STATISTICS.finditer(text):
        if match.group("kind") != kind:
            continue
        out.append({k: float(v) for k, v in match.groupdict().items() if k != "kind"})
    return out


def _difference(after: Sequence[float], before: Sequence[float]) -> list[float]:
    before = list(before) + [0.0] * (len(after) - len(before))
    return [a - b for a, b in zip(after, before, strict=True)]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Server:
    """A running ``llama-server`` (a context manager): started with ``config``, its log at ``log``."""

    def __init__(self, config: ServerConfig, log: Path) -> None:
        self.config = config
        self.log = Path(log)
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.process: subprocess.Popen[bytes] | None = None
        self.console = self.log.with_suffix(".console")

    def __enter__(self) -> Server:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        for path in (self.log, self.console):
            if path.exists():
                path.unlink()
        env = {**os.environ, **dict(self.config.env)}
        binary_dir = str(Path(self.config.binary_dir))
        env["LD_LIBRARY_PATH"] = binary_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        with open(self.console, "wb") as console:
            self.process = subprocess.Popen(command(self.config, self.port, self.log), stdout=console,
                                            stderr=subprocess.STDOUT, env=env, start_new_session=True)
        deadline = time.monotonic() + HEALTH_TIMEOUT
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.process.returncode} while loading:\n"
                                   + self.tail())
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as response:
                    if response.status == 200:
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(0.5)
        self.__exit__(None, None, None)
        raise TimeoutError(f"llama-server did not become healthy in {HEALTH_TIMEOUT:.0f} s:\n" + self.tail())

    def __exit__(self, *_: Any) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGTERM)
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=30)

    def tail(self, lines: int = 40) -> str:
        texts = []
        for path in (self.console, self.log):
            if path.exists():
                texts.append("\n".join(path.read_text(errors="replace").splitlines()[-lines:]))
        return "\n".join(texts)

    def _get(self, path: str) -> str:
        with urllib.request.urlopen(self.url + path, timeout=60) as response:
            return response.read().decode("utf-8", errors="replace")

    def metrics(self) -> dict[str, Any]:
        return parse_metrics(self._get("/metrics"))

    def statistics(self) -> list[dict[str, float]]:
        return parse_statistics(self.log.read_text(errors="replace")) if self.log.exists() else []

    def _statistics_after(self, count: int, wait: float = 5.0) -> list[dict[str, float]]:
        """The log's statistics lines once there are more than ``count`` (the logger writes asynchronously)."""
        deadline = time.monotonic() + wait
        lines = self.statistics()
        while len(lines) <= count and time.monotonic() < deadline:
            time.sleep(0.05)
            lines = self.statistics()
        return lines

    def generate(self, ids: Sequence[int], n_predict: int) -> dict[str, Any]:
        """One greedy request and its response alone, without the engine's counters: several can run at once on a
        server of ``parallel`` slots (the rollouts of Stage 1). The tokens end with the stop token if one ended
        the response (``stop_type`` "eos")."""
        body = json.dumps(request_body(ids, n_predict)).encode("utf-8")
        request = urllib.request.Request(self.url + "/completion", data=body,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            reply = json.loads(response.read().decode("utf-8"))
        timings = reply.get("timings", {})
        return {"tokens": [int(t) for t in reply.get("tokens", [])], "stop_type": reply.get("stop_type"),
                "prompt_n": int(timings.get("prompt_n", -1)), "predicted_n": int(timings.get("predicted_n", 0)),
                "predicted_ms": float(timings.get("predicted_ms", 0.0))}

    def complete(self, ids: Sequence[int], n_predict: int) -> dict[str, Any]:
        """One request and what the engine counted for it (module docstring)."""
        before = self.metrics()
        stats_before = self.statistics() if self.config.drafter is not None else []
        body = json.dumps(request_body(ids, n_predict)).encode("utf-8")
        request = urllib.request.Request(self.url + "/completion", data=body,
                                         headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            reply = json.loads(response.read().decode("utf-8"))
        wall = (time.perf_counter() - start) * 1000.0
        after = self.metrics()
        timings = reply.get("timings", {})
        record: dict[str, Any] = {
            "prompt_tokens": len(ids), "tokens": [int(t) for t in reply.get("tokens", [])],
            "stop_type": reply.get("stop_type"), "predicted_n": int(timings.get("predicted_n", 0)),
            "predicted_ms": float(timings.get("predicted_ms", 0.0)), "prompt_ms": float(timings.get("prompt_ms", 0.0)),
            "prompt_n": int(timings.get("prompt_n", -1)),
            "draft_n": int(timings.get("draft_n", 0)), "draft_accepted": int(timings.get("draft_n_accepted", 0)),
            "verify_steps": int(after.get("spec_decode_num_drafts_total", 0)
                                - before.get("spec_decode_num_drafts_total", 0)),
            "accepted_per_position": _difference(after["accepted_per_position"], before["accepted_per_position"]),
            "decode_calls": int(after.get("n_decode_total", 0) - before.get("n_decode_total", 0)),
            "wall_ms": wall}
        if self.config.drafter is not None:
            stats = self._statistics_after(len(stats_before))
            if len(stats) <= len(stats_before):
                raise RuntimeError("the server's log has no new drafter statistics after a request (-lv 4 is needed)")
            last, first = stats[-1], (stats_before[-1] if stats_before else None)

            def delta(key: str) -> float:
                return last[key] - (first[key] if first else 0.0)

            record.update({"drafter_ms": delta("t_draft"), "drafter_calls": int(delta("draft")),
                           "drafter_tokens": int(delta("gen_tokens")), "drafter_accepted": int(delta("acc_tokens"))})
        return record


def run_cell(name: str, config: ServerConfig, prompts: Sequence[Mapping[str, Any]], n_predict: int, out: Path,
             warmup: int = 16) -> dict[str, Any]:
    """One cell: a server for ``config``, a warm-up request (``warmup`` tokens of the first prompt, not recorded),
    then every prompt in order, each record appended to ``out/records.jsonl`` as it comes. A finished cell writes
    ``out/cell.json`` and ``out/.done`` and is skipped when asked again; an unfinished one is run again whole."""
    out = Path(out)
    if (out / ".done").exists():
        return json.loads((out / "cell.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / "records.jsonl"
    if records_path.exists():
        records_path.unlink()
    started = time.time()
    with Server(config, out / "server.log") as server, open(records_path, "w", encoding="utf-8") as handle:
        if warmup and prompts:
            server.complete(prompts[0]["ids"], warmup)
        for prompt in prompts:
            record = {"cell": name, "id": prompt["id"], "lang": prompt.get("lang"),
                      **server.complete(prompt["ids"], n_predict)}
            handle.write(json.dumps(record) + "\n")
            handle.flush()
    version = _version(config)
    summary = {"cell": name, "config": asdict(config), "n_predict": n_predict, "prompts": len(prompts),
               "seconds": time.time() - started, "llama_cpp": version}
    (out / "cell.json").write_text(json.dumps(summary, indent=2))
    (out / ".done").write_text("")
    return summary


def _version(config: ServerConfig) -> str | None:
    env = {**os.environ, "LD_LIBRARY_PATH": str(Path(config.binary_dir))}
    try:
        text = subprocess.run([str(Path(config.binary_dir) / "llama-server"), "--version"], capture_output=True,
                              text=True, timeout=60, env=env, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in (text.stdout + text.stderr).splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip()
    return None


def read_records(out: Path) -> Iterator[dict[str, Any]]:
    path = Path(out) / "records.jsonl"
    if not path.exists():
        return
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
