# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_rollouts.py -- Stage 1's training data (``docs/e2_qat.md``, Section 5.2; T6, T7): the deployed target's own
greedy rollouts in llama.cpp's server, many requests at once, within a time budget.

    python -m chat_vpa.e2_qat_rollouts write --prompts RUN/prompts --models RUN0/models.json \\
        --backend ASSETS/llama.cpp/backend.json --out RUN/rollouts --hours 2.5 --parallel 32 --n-predict 1024
    python -m chat_vpa.e2_qat_rollouts summary --out RUN/rollouts

**The engine** is Stage 0's (``e2_qat_engine``): ``llama-server`` of ``b13002`` with Google's Q4_0 file, flash
attention off, greedy, the prompt as token ids (E1's ``chat_ids``: one user turn, thinking off), at most
``--n-predict`` new tokens, stopping at the model's end-of-generation tokens; but with ``--parallel`` slots served at
once (continuous batching), each slot a context of ``--context`` / ``--parallel`` tokens, and the log at warning
level. A prompt longer than a slot's context less the budget is left out and counted. A batched decode can choose
another token than a single one at a near tie (Stage 0's K0-3 found such partings between the engine's own
configurations), so a rollout is the engine's greedy continuation under batching, not token for token Stage 0's
plain run; training targets need the engine's choices, not one configuration's.

**Order and budget.** The held-out prompts (256) are rolled out first, then the training prompts in the mix's order,
so that whatever the time budget leaves written is a prefix of the mix (``e2_qat_data``: every prefix holds the
registered shares). Requests are taken in that order by ``--parallel`` workers; once the budget (all the time
spent writing, over every run of the writer) is reached, no request is started, the ones running finish, and the
writer ends. Rollouts are written in chunks of ``--chunk`` in the order they finish, each chunk whole with a
metadata file written last (E1's format: ``chunk-NNNNN.jsonl`` and ``.json``), so a stopped writer resumes with the
prompts no chunk holds. A request that fails is tried once more, then recorded in ``failed.jsonl``.

**A rollout** (E1's fields, which ``e1_train.prepare`` reads): ``id``, ``number``, ``domain``, ``lang``,
``source_id``, ``prompt_ids``, ``response_ids`` (the tokens before the stop token), ``stop_id`` (the
end-of-generation token that ended it, or null when the budget did), ``stop_type`` and ``text`` (for inspection).

**The gate (T7).** If fewer than ``--min-train`` (6,000) training rollouts are written when the writer ends, it
writes ``gate.json`` with ``holds: false`` and exits with status 3: Stage 1 stops there.
"""

from __future__ import annotations

import argparse
import json
import queue
import socket
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from chat_vpa.e1_common import write_json

__all__ = ["MIN_TRAIN", "chunk_paths", "done_numbers", "rollout_record", "run_requests", "spent_seconds",
           "summarize"]

MIN_TRAIN = 6_000
SPLITS = ("heldout", "train")


def chunk_paths(out: Path, index: int) -> tuple[Path, Path]:
    """The records and the metadata of chunk ``index`` (E1's names); the metadata is written last."""
    return out / f"chunk-{index:05d}.jsonl", out / f"chunk-{index:05d}.json"


def _chunks(out: Path) -> list[Path]:
    return sorted(p for p in Path(out).glob("chunk-*.json") if p.with_suffix(".jsonl").exists())


def done_numbers(out: Path) -> set[int]:
    """The numbers of the prompts that finished chunks under ``out`` hold."""
    numbers: set[int] = set()
    for meta in _chunks(out):
        with open(meta.with_suffix(".jsonl"), encoding="utf-8") as handle:
            numbers.update(json.loads(line)["number"] for line in handle if line.strip())
    return numbers


def spent_seconds(out: Path) -> float:
    """The writing time of every finished chunk under ``out``'s splits (what the budget counts)."""
    return sum(json.loads(p.read_text())["seconds"] for split in SPLITS for p in _chunks(Path(out) / split))


def rollout_record(row: dict[str, Any], prompt_ids: Sequence[int], reply: dict[str, Any]) -> dict[str, Any]:
    """A rollout from the server's reply (``Server.generate``): its tokens end with the stop token when one ended
    the response."""
    tokens = list(reply["tokens"])
    stopped = reply.get("stop_type") == "eos" and bool(tokens)
    return {"id": row["id"], "number": row["number"], "domain": row.get("domain"), "lang": row.get("lang"),
            "source_id": row.get("source_id"), "prompt_ids": [int(t) for t in prompt_ids],
            "response_ids": tokens[:-1] if stopped else tokens, "stop_id": tokens[-1] if stopped else None,
            "stop_type": reply.get("stop_type")}


def run_requests(count: int, request: Callable[[int], dict[str, Any]], workers: int, deadline: float | None,
                 on_result: Callable[[int, dict[str, Any] | None, str | None], None],
                 alive: Callable[[], bool] = lambda: True) -> dict[str, int]:
    """Requests 0 .. ``count`` - 1 (``request(index)``, which returns the reply) by ``workers`` threads, taken in
    order; none is started after ``deadline`` (``time.monotonic()``). ``on_result(index, reply, error)`` is called
    in this thread as each finishes; a request that raises is tried once more, then reported with its error.
    Returns what was started, finished and failed."""
    lock = threading.Lock()
    taken = iter(range(count))
    results: queue.Queue[tuple[int, dict[str, Any] | None, str | None]] = queue.Queue()
    halted = threading.Event()

    def work() -> None:
        while not halted.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                return
            with lock:
                index = next(taken, None)
            if index is None:
                return
            reply, error = None, None
            for _ in range(2):
                try:
                    reply = request(index)
                    error = None
                    break
                except Exception as failure:                         # noqa: BLE001 - recorded, retried once
                    error = f"{type(failure).__name__}: {failure}"[:500]
                    if not alive():
                        halted.set()
                        break
            results.put((index, reply, error))

    threads = [threading.Thread(target=work, daemon=True) for _ in range(max(1, workers))]
    for thread in threads:
        thread.start()
    counts = {"finished": 0, "failed": 0}
    while any(t.is_alive() for t in threads) or not results.empty():
        try:
            index, reply, error = results.get(timeout=0.5)
        except queue.Empty:
            continue
        counts["failed" if reply is None else "finished"] += 1
        on_result(index, reply, error)
    for thread in threads:
        thread.join()
    counts["started"] = counts["finished"] + counts["failed"]
    if halted.is_set():
        raise RuntimeError("the server stopped while rollouts were running (its log says why)")
    return counts


class ChunkWriter:
    """Rollouts written in chunks of ``size`` as they finish (module docstring)."""

    def __init__(self, out: Path, size: int, decode: Callable[[list[int]], str]) -> None:
        self.out, self.size, self.decode = Path(out), size, decode
        self.out.mkdir(parents=True, exist_ok=True)
        self.index = len(_chunks(self.out))
        self.pending: list[dict[str, Any]] = []
        self.since = time.monotonic()
        self.written = 0

    def add(self, record: dict[str, Any]) -> None:
        self.pending.append(record)
        if len(self.pending) >= self.size:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        records = sorted(self.pending, key=lambda r: r["number"])
        self.pending = []
        data, info = chunk_paths(self.out, self.index)
        tmp = data.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps({**record, "text": self.decode(record["response_ids"])}, ensure_ascii=False)
                             + "\n")
        tmp.replace(data)
        now = time.monotonic()
        seconds = now - self.since
        self.since = now
        tokens = sum(len(r["response_ids"]) + (r["stop_id"] is not None) for r in records)
        meta = {"chunk": self.index, "prompts": len(records), "seconds": seconds,
                "response_tokens": sum(len(r["response_ids"]) for r in records), "generated_tokens": tokens,
                "prompt_tokens": sum(len(r["prompt_ids"]) for r in records),
                "budget_stops": sum(r["stop_id"] is None for r in records),
                "first_number": records[0]["number"], "last_number": records[-1]["number"],
                "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        write_json(info, meta)
        self.index += 1
        self.written += len(records)
        print(f"  {self.out.name} chunk {meta['chunk']}: {len(records)} rollouts in {seconds:.0f} s "
              f"({len(records) / max(seconds, 1e-9):.2f} rollouts/s, {tokens / max(seconds, 1e-9):.0f} generated "
              f"tokens/s), {meta['budget_stops']} at the budget", flush=True)


def write(args: argparse.Namespace) -> int:
    import transformers

    from chat_vpa.e1_common import chat_ids
    from chat_vpa.e2_qat_data import read_rows
    from chat_vpa.e2_qat_engine import Server, ServerConfig

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_info = json.loads(Path(args.models).read_text())
    backend = json.loads(Path(args.backend).read_text())
    side = backend.get(args.device)
    if not side:
        raise SystemExit(f"{args.backend} names no {args.device} build")
    slot = args.context // args.parallel
    longest = slot - args.n_predict - 1
    if longest < 16:
        raise SystemExit(f"a slot of {slot} tokens leaves no room for a prompt beside {args.n_predict} new tokens")
    target = str(args.target or model_info["targets"]["qat"])
    settings = {"target": target, "n_predict": args.n_predict, "parallel": args.parallel,
                "context": args.context, "slot_context": slot, "chunk": args.chunk, "hours": args.hours,
                "device": args.device, "build": side.get("version"), "backend": side.get("backend")}
    previous = out / "writer.json"
    if previous.exists():
        before = json.loads(previous.read_text())
        changed = {k: (before.get(k), v) for k, v in settings.items() if k != "hours" and before.get(k) != v}
        if changed:
            raise SystemExit(f"{out} was written with other settings: {changed}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_info["hf_target"])
    splits = {"heldout": read_rows(Path(args.prompts) / "heldout.jsonl"),
              "train": read_rows(Path(args.prompts) / "train.jsonl", args.limit)}
    spent = spent_seconds(out)
    deadline = time.monotonic() + max(0.0, args.hours * 3600.0 - spent)
    write_json(previous, {"what": "E2 Track 2, Stage 1's rollouts (docs/e2_qat.md, Section 5.2), measured", **settings,
                          "prompts": str(args.prompts), "stage0_models": str(args.models),
                          "host": socket.gethostname(), "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
    config = ServerConfig(binary_dir=side["dir"], target=target, gpu=bool(side.get("gpu")),
                          threads=args.threads if not side.get("gpu") else None, context=args.context,
                          parallel=args.parallel, log_level=args.log_level,
                          env=tuple(sorted((side.get("env") or {}).items())))
    print(f"rollouts: {args.parallel} slots of {slot} tokens, prompts of at most {longest} tokens, "
          f"{args.n_predict} new tokens; {spent / 3600:.2f} h of {args.hours} h spent", flush=True)
    failed_path = out / "failed.jsonl"
    long_path = out / "too_long.jsonl"
    tokenizer_lock = threading.Lock()
    with Server(config, out / "server.log") as server:
        for split in SPLITS:
            done = done_numbers(out / split)
            longer = {json.loads(line)["number"] for line in open(long_path, encoding="utf-8")
                      if line.strip() and json.loads(line)["split"] == split} if long_path.exists() else set()
            todo = [r for r in splits[split] if r["number"] not in done and r["number"] not in longer]
            if not todo:
                continue
            if split == "train" and time.monotonic() >= deadline:
                break
            writer = ChunkWriter(out / split, args.chunk,
                                 lambda ids: tokenizer.decode(ids, skip_special_tokens=True))
            print(f"{split}: {len(todo)} prompts to roll out ({len(done)} done before)", flush=True)

            def request(index: int, todo: list[dict[str, Any]] = todo) -> dict[str, Any]:
                with tokenizer_lock:                         # a fast tokenizer is not safe to call from threads
                    ids = chat_ids(tokenizer, todo[index]["prompt"])
                if len(ids) > longest:
                    return {"too_long": len(ids)}
                return {**server.generate(ids, args.n_predict), "prompt_ids": ids}

            def on_result(index: int, reply: dict[str, Any] | None, error: str | None,
                          todo: list[dict[str, Any]] = todo, split: str = split,
                          writer: ChunkWriter = writer) -> None:
                row = todo[index]
                if reply is None or "too_long" in reply:
                    name = failed_path if reply is None else long_path
                    with open(name, "a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"split": split, "number": row["number"], "id": row["id"],
                                                 **({"error": error} if reply is None else
                                                    {"tokens": reply["too_long"]})}) + "\n")
                    return
                writer.add(rollout_record(row, reply["prompt_ids"], reply))

            alive = lambda: server.process is not None and server.process.poll() is None  # noqa: E731
            try:
                counts = run_requests(len(todo), request, args.parallel, None if split == "heldout" else deadline,
                                      on_result, alive)
            finally:
                writer.flush()
            print(f"{split}: {writer.written} written; {counts['failed']} failed of {counts['started']} started",
                  flush=True)
    summary = summarize(out)
    write_json(out / "summary.json", summary)
    print(summary_line(summary), flush=True)
    written = summary["splits"]["train"]["rollouts"]
    gate = {"written": written, "min": args.min_train, "holds": written >= args.min_train,
            "hours_spent": summary["hours"]}
    write_json(out / "gate.json", gate)
    if not gate["holds"]:
        print(f"STOP: {written} training rollouts written, fewer than {args.min_train} (T7)", flush=True)
        return 3
    return 0


def summarize(out: Path) -> dict[str, Any]:
    """The chunks written so far under each split, added up (rates *measured*), by language and domain."""
    out = Path(out)
    result: dict[str, Any] = {"splits": {}}
    hours = 0.0
    for split in SPLITS:
        metas = [json.loads(p.read_text()) for p in _chunks(out / split)]
        rollouts = sum(m["prompts"] for m in metas)
        seconds = sum(m["seconds"] for m in metas)
        tokens = sum(m["response_tokens"] for m in metas)
        generated = sum(m.get("generated_tokens", m["response_tokens"]) for m in metas)
        by_lang: dict[str, int] = {}
        by_domain: dict[str, int] = {}
        for meta in _chunks(out / split):
            with open(meta.with_suffix(".jsonl"), encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        by_lang[str(row.get("lang"))] = by_lang.get(str(row.get("lang")), 0) + 1
                        by_domain[str(row.get("domain"))] = by_domain.get(str(row.get("domain")), 0) + 1
        result["splits"][split] = {
            "chunks": len(metas), "rollouts": rollouts, "response_tokens": tokens,
            "mean_response_tokens": tokens / rollouts if rollouts else None,
            "mean_prompt_tokens": sum(m["prompt_tokens"] for m in metas) / rollouts if rollouts else None,
            "budget_stops": sum(m["budget_stops"] for m in metas), "seconds": seconds,
            "rollouts_per_second": rollouts / seconds if seconds > 0 else None,
            "generated_tokens_per_second": generated / seconds if seconds > 0 else None,
            "by_language": by_lang, "by_domain": by_domain}
        hours += seconds / 3600.0
    result["hours"] = hours
    for name in ("failed.jsonl", "too_long.jsonl"):
        path = out / name
        result[name.split(".")[0]] = sum(1 for line in open(path, encoding="utf-8") if line.strip()) \
            if path.exists() else 0
    return result


def summary_line(summary: dict[str, Any]) -> str:
    parts = []
    for split, s in summary["splits"].items():
        parts.append(f"{split}: {s['rollouts']} rollouts ({s['by_language']}), mean response "
                     f"{s['mean_response_tokens'] or 0:.0f} tokens, {s['budget_stops']} at the budget, "
                     f"{s['generated_tokens_per_second'] or 0:.0f} generated tokens/s")
    return "; ".join(parts) + (f"; {summary['hours']:.2f} h spent (measured); {summary['failed']} failed, "
                               f"{summary['too_long']} prompts too long")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Track 2, Stage 1: the target's own rollouts in llama.cpp",
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--prompts", type=Path, required=True, help="e2_qat_data's directory (train.jsonl, heldout.jsonl)")
    w.add_argument("--models", type=Path, required=True, help="Stage 0's models.json")
    w.add_argument("--target", type=Path, default=None, help="the target's GGUF file (default: models.json's QAT "
                                                             "Q4_0 file)")
    w.add_argument("--backend", type=Path, required=True, help="runs/assets/llama.cpp/backend.json")
    w.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--hours", type=float, default=2.5)
    w.add_argument("--parallel", type=int, default=32)
    w.add_argument("--context", type=int, default=32 * 3_072)
    w.add_argument("--n-predict", type=int, default=1_024)
    w.add_argument("--chunk", type=int, default=512)
    w.add_argument("--threads", type=int, default=4, help="CPU threads (the CPU build only)")
    w.add_argument("--log-level", type=int, default=2)
    w.add_argument("--min-train", type=int, default=MIN_TRAIN)
    w.add_argument("--limit", type=int, default=None, help="only the first N training prompts (dry runs)")
    s = sub.add_parser("summary")
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "write":
        return write(args)
    summary = summarize(args.out)
    write_json(Path(args.out) / "summary.json", summary)
    print(summary_line(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
