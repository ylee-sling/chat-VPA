# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_data.py -- E2's data (docs/e2.md, Section 5): a multi-domain training mix whose responses are the frozen
target's own greedy rollouts of up to 1,024 new tokens, a development set from another source, and a sealed test
set.

    python -m chat_vpa.e2_data prompts --ultrachat ASSETS/data/ultrachat_200k_train/data/train_sft-*.parquet \\
        --dolly ASSETS/e2/dolly/databricks-dolly-15k.jsonl --code-alpaca ASSETS/e2/code_alpaca/code_alpaca_20k.json \\
        --no-robots ASSETS/e2/no_robots/data/test*.parquet --dev runs/e1-protocol/prompts/ifeval.jsonl \\
        --count 24000 --held-out 256 --out runs/e2/prompts
    python -m chat_vpa.e2_data rollouts --model MODEL --prompts runs/e2/prompts/train.jsonl --hours 3 \\
        --out runs/e2/rollouts/train
    python -m chat_vpa.e2_data summary --out runs/e2/rollouts/train

The training mix (``build_mix``). Three domains, each from a source of its own, read in file order under E1's
rule for a prompt (non-blank, at most ``--max-chars`` characters):

    chat          UltraChat-200K ``train_sft``, first user turns (E1's training source)
    instruction   databricks-dolly-15k: the instruction, with its context passage after a blank line
    code          CodeAlpaca-20k: the instruction, with its input after a blank line

The domains are interleaved at fixed shares (``SHARES``) by a deficit rule, so that *every prefix* of the mix has
those shares: the rollout writer may stop at its time budget, and what it wrote is still the registered mix. Every
third prompt of a domain gets a format directive appended (``directive_for``: lists, tables, paragraph counts,
JSON, YAML; for code: a fenced block, JSON with code and explanation), which makes the second half of each
domain's name: instruction and formatting, code and JSON. The directives were written for this file and are not
taken from any benchmark. A prompt whose text is a development or a test prompt is left out and counted. A
source that is missing is left out, its share goes to the others in proportion, and the manifest says so. The
first ``--held-out`` prompts of the mix are the held-out set of the training curves; the rest train.

The development set is not built here: it is IFEval, which E1's protocol run spent as a test set (docs/e2.md).
The test set is the 500 ``test`` prompts of No Robots, written once as ``test.jsonl`` with ids under
``e2-test/``. **It is sealed**: ``refuse_sealed`` stops every reader of prompts, rollouts and continuations that
meets such an id, and no command of Stage 0 or Stage 1 opens the file except this one, which compares texts to
keep the training mix disjoint from it.

The rollouts (``write_rollouts``). E1's rollout rule (one user turn in the chat template, thinking off, greedy,
the model's own ``generate`` in bfloat16, batched with left padding, a batch halved on out-of-memory), with a
budget of ``--segments`` x ``--segment`` = 2 x 512 new tokens run in two stages per chunk: every prompt for 512
tokens, then the responses that reached 512 for 512 more, from prompt and first half read again. A batch of
``generate`` runs until its longest row ends, so one stage of 1,024 would spend most of its passes on rows that
had stopped; two stages keep the batches full. In bfloat16 a response's tokens can depend on the batch it shares
(docs/e1.md, Section 10.2) and on the second stage's re-read; every rollout is still the target's greedy choice
along itself up to that rounding, and the drafter is trained and counted on the tokens as written. Chunks are
E1's format and resumable; ``--hours`` ends the run before a chunk that would not fit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from chat_vpa.e1_common import file_sha256, write_json

__all__ = ["CODE_DIRECTIVES", "SEALED_PREFIX", "SHARES", "TEXT_DIRECTIVES", "build_mix", "code_alpaca_prompts",
           "directive_for", "dolly_prompts", "interleave", "normalise", "refuse_sealed", "two_stage_chunk",
           "write_rollouts"]

SEALED_PREFIX = "e2-test/"
SHARES: dict[str, float] = {"chat": 0.40, "instruction": 0.30, "code": 0.30}
DIRECTIVE_EVERY = 3

TEXT_DIRECTIVES: tuple[str, ...] = (
    "Format the answer as a numbered list.",
    "Respond with a single JSON object and nothing else.",
    "Answer in exactly three short paragraphs.",
    "Present the answer as a Markdown table.",
    'Respond in JSON with the keys "answer" and "reasoning".',
    "Use bullet points, with at most five bullets.",
    "Start with a one-sentence summary, then give the details under Markdown headings.",
    "Return the result as a JSON array of strings.",
    "Keep the answer under 80 words.",
    "Write the answer as a step-by-step guide.",
    "Give the answer as YAML.",
    "End the answer with a line that begins with 'Summary:'.",
)
CODE_DIRECTIVES: tuple[str, ...] = (
    "Return only the code, in one fenced code block.",
    'Respond with a JSON object with the keys "code" and "explanation".',
    "Add a short docstring and type hints, and show one usage example.",
    'After the code, give its time and space complexity as JSON with the keys "time" and "space".',
)


def normalise(text: str) -> str:
    return " ".join(text.split())


def refuse_sealed(ids: Iterable[str]) -> None:
    """Stop if any id belongs to the sealed test set (docs/e2.md, Section 5.3)."""
    for item in ids:
        if str(item).startswith(SEALED_PREFIX):
            raise SystemExit(f"{item} is a prompt of E2's sealed test set: it is read by the protocol run only "
                             "(docs/e2.md, Section 5.3)")


def directive_for(domain: str, number: int) -> str | None:
    """The format directive of the ``number``-th prompt of ``domain`` (every third prompt has one)."""
    if number % DIRECTIVE_EVERY:
        return None
    pool = CODE_DIRECTIVES if domain == "code" else TEXT_DIRECTIVES
    return pool[(number // DIRECTIVE_EVERY) % len(pool)]


def _join(first: Any, second: Any) -> str:
    first, second = str(first or "").strip(), str(second or "").strip()
    return f"{first}\n\n{second}" if first and second else first or second


def dolly_prompts(path: str | Path) -> Iterator[tuple[str, str]]:
    """(id, prompt) of databricks-dolly-15k's rows, in file order: the instruction, then its context."""
    with open(path, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                row = json.loads(line)
                yield f"dolly/{index}", _join(row.get("instruction"), row.get("context"))


def code_alpaca_prompts(path: str | Path) -> Iterator[tuple[str, str]]:
    """(id, prompt) of CodeAlpaca-20k's rows, in file order: the instruction, then its input."""
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    for index, row in enumerate(rows):
        yield f"code_alpaca/{index}", _join(row.get("instruction"), row.get("input"))


def ultrachat_prompts(paths: Sequence[str | Path]) -> Iterator[tuple[str, str]]:
    from chat_vpa.e1_prompts import first_turns

    for prompt_id, prompt in first_turns(paths):
        yield f"ultrachat/train_sft/{prompt_id}", prompt or ""


def interleave(shares: dict[str, float], count: int, available: Callable[[str], bool]) -> Iterator[str]:
    """``count`` domain names such that every prefix holds the domains at ``shares``: each place goes to the domain
    furthest below its share (ties in the order of ``shares``). A domain for which ``available`` turns false is
    dropped and the others keep their proportions."""
    live = [d for d in shares if shares[d] > 0]
    taken = dict.fromkeys(live, 0)
    order = list(shares)
    for _ in range(count):
        live = [d for d in live if available(d)]
        if not live:
            return
        total = sum(shares[d] for d in live)
        done = sum(taken[d] for d in live)
        domain = max(live, key=lambda d: (shares[d] / total * (done + 1) - taken[d], -order.index(d)))
        taken[domain] += 1
        yield domain


def build_mix(sources: dict[str, Iterator[tuple[str, str]]], count: int, max_chars: int = 4000,
              exclude: Iterable[str] = (), shares: dict[str, float] | None = None
              ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The first ``count`` prompts of the mix (module docstring) and what was counted while building it."""
    shares = dict(shares or SHARES)
    unknown = set(sources) - set(shares)
    if unknown:
        raise ValueError(f"no share is registered for {sorted(unknown)}")
    excluded = {normalise(text) for text in exclude}
    numbers = dict.fromkeys(sources, 0)
    dropped = dict.fromkeys(sources, 0)
    pending: dict[str, dict[str, Any] | None] = {}

    def pull(domain: str) -> dict[str, Any] | None:
        for source_id, text in sources[domain]:
            if not text or not text.strip() or len(text) > max_chars:
                continue
            if normalise(text) in excluded:
                dropped[domain] += 1
                continue
            number = numbers[domain]
            numbers[domain] += 1
            directive = directive_for(domain, number)
            return {"id": f"e2-train/{domain}/{source_id}", "domain": domain, "directive": directive,
                    "prompt": text if directive is None else f"{text.rstrip()}\n\n{directive}"}
        return None

    def available(domain: str) -> bool:
        if domain not in sources:
            return False
        if domain not in pending:
            pending[domain] = pull(domain)
        return pending[domain] is not None

    rows: list[dict[str, Any]] = []
    for domain in interleave(shares, count, available):
        row = pending.pop(domain)
        assert row is not None
        rows.append({"number": len(rows), **row})
    by_domain = {d: sum(r["domain"] == d for r in rows) for d in shares}
    info = {"count": len(rows), "by_domain": by_domain, "shares": shares,
            "missing_sources": sorted(set(shares) - set(sources)),
            "with_directive": sum(r["directive"] is not None for r in rows),
            "left_out_as_dev_or_test": dropped, "max_chars": max_chars}
    return rows, info


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    if not rows:
        raise SystemExit(f"{path} holds no prompt")
    return rows


def _readable(name: str, make: Callable[[], Iterator[tuple[str, str]]]) -> list[tuple[str, str]] | None:
    """A source's rows, or None (with a printed note) if its file cannot be read as expected: the source is then
    left out as a missing one, and the manifest says so."""
    try:
        return list(make())
    except Exception as error:  # noqa: BLE001 - reported; the mix is built from the sources that read
        print(f"NOTE: {name} could not be read and is left out: {type(error).__name__}: {str(error)[:200]}", flush=True)
        return None


def _prompts(args: argparse.Namespace) -> int:
    from chat_vpa.e1_common import read_prompts
    from chat_vpa.e1_prompts import first_turns

    out: Path = args.out
    dev = [row["prompt"] for row in read_prompts(args.dev)] if args.dev else []
    test_rows: list[dict[str, Any]] = []
    if args.no_robots:
        rows = _readable("No Robots' test split (the sealed test set)", lambda: first_turns(args.no_robots))
        for prompt_id, prompt in rows or []:
            if prompt and prompt.strip():
                test_rows.append({"id": f"{SEALED_PREFIX}no_robots/{prompt_id}", "prompt": prompt})
    sources: dict[str, Iterator[tuple[str, str]]] = {}
    files: dict[str, list[str]] = {}
    if args.ultrachat:
        sources["chat"], files["chat"] = ultrachat_prompts(args.ultrachat), [str(p) for p in args.ultrachat]
    for domain, path, reader in (("instruction", args.dolly, dolly_prompts), ("code", args.code_alpaca, code_alpaca_prompts)):
        rows = _readable(str(path), lambda path=path, reader=reader: reader(path)) if path else None
        if rows:
            sources[domain], files[domain] = iter(rows), [str(path)]
    if "chat" not in sources:
        raise SystemExit("the training mix needs UltraChat's train_sft files (--ultrachat)")
    rows, info = build_mix(sources, args.count + args.held_out, args.max_chars,
                           [*dev, *(r["prompt"] for r in test_rows)])
    if len(rows) <= args.held_out:
        raise SystemExit(f"only {len(rows)} prompts qualify: nothing is left to train on")
    held = [{**r, "id": r["id"].replace("e2-train/", "e2-heldout/", 1)} for r in rows[:args.held_out]]
    train = [{**r, "number": i} for i, r in enumerate(rows[args.held_out:])]
    _write_rows(out / "heldout.jsonl", held)
    _write_rows(out / "train.jsonl", train)
    sealed = None
    if test_rows:
        _write_rows(out / "test.jsonl", test_rows)
        sealed = {"file": "test.jsonl", "count": len(test_rows), "sha256": file_sha256(out / "test.jsonl"),
                  "source": "HuggingFaceH4/no_robots, split test", "ids": f"{SEALED_PREFIX}no_robots/<prompt_id>",
                  "rule": "read by the protocol run only (docs/e2.md, Section 5.3)"}
    manifest = {"what": "E2's prompts (docs/e2.md, Section 5)", **info, "held_out": len(held), "train": len(train),
                "dev": {"file": str(args.dev), "count": len(dev), "sha256": file_sha256(args.dev)} if args.dev else None,
                "sealed_test": sealed, "text_directives": list(TEXT_DIRECTIVES), "code_directives": list(CODE_DIRECTIVES),
                "sources": {d: {Path(f).name: file_sha256(f) for f in sorted(paths)} for d, paths in files.items()},
                "sha256": {"train.jsonl": file_sha256(out / "train.jsonl"),
                           "heldout.jsonl": file_sha256(out / "heldout.jsonl")}}
    write_json(out / "manifest.json", manifest)
    print(f"{out}: {len(train)} training and {len(held)} held-out prompts, by domain {info['by_domain']}; "
          f"{info['with_directive']} with a format directive; left out as development or test prompts: "
          f"{info['left_out_as_dev_or_test']}; missing sources: {info['missing_sources'] or 'none'}; "
          + (f"sealed test set: {sealed['count']} prompts, sha256 {sealed['sha256'][:12]}" if sealed
             else "NO sealed test set was written (--no-robots)"))
    return 0


# ---------------------------------------------------------------------------------------------
# rollouts
# ---------------------------------------------------------------------------------------------

Generate = Callable[[list[list[int]], int], list[tuple[list[int], int | None]]]


def two_stage_chunk(rows: Sequence[dict[str, Any]], prompt_ids: Sequence[Sequence[int]], batch_size: int,
                    generate: Generate, segment: int, segments: int, log: Callable[[str], None] | None = None
                    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The rollouts of one chunk in ``segments`` stages of ``segment`` new tokens (module docstring), in prompt
    order, and what the chunk measured. ``generate(batch, new_tokens)`` maps prompt id lists to (response, stop)
    pairs."""
    from chat_vpa.e1_rollouts import run_chunk

    responses: list[list[int]] = [[] for _ in rows]
    stops: list[int | None] = [None] * len(rows)
    live = list(range(len(rows)))
    seconds, halvings, batches, size, continued = 0.0, 0, 0, batch_size, []
    for stage in range(segments):
        if not live:
            break
        part = [{"id": rows[i]["id"], "number": i} for i in live]
        inputs = [list(prompt_ids[i]) + responses[i] for i in live]
        records, meta = run_chunk(part, inputs, size, lambda batch: generate(batch, segment), log)
        seconds += meta["seconds"]
        halvings += meta["halvings"]
        batches += meta["batches"]
        size = meta["batch_size_at_end"]
        continued.append(len(live))
        still = []
        for record in records:
            i = record["number"]
            responses[i] = responses[i] + record["response_ids"]
            stops[i] = record["stop_id"]
            if record["stop_id"] is None and len(record["response_ids"]) >= segment and stage + 1 < segments:
                still.append(i)
        live = still
    out = [{"id": row["id"], "number": int(row.get("number", i)), "domain": row.get("domain"),
            "prompt_ids": [int(t) for t in prompt_ids[i]], "response_ids": responses[i], "stop_id": stops[i]}
           for i, row in enumerate(rows)]
    domains: dict[str, int] = {}
    for row in rows:
        domains[str(row.get("domain"))] = domains.get(str(row.get("domain")), 0) + 1
    meta = {"prompts": len(rows), "response_tokens": sum(len(r) for r in responses),
            "prompt_tokens": sum(len(p) for p in prompt_ids), "budget_stops": sum(s is None for s in stops),
            "seconds": seconds, "batch_size": batch_size, "batch_size_at_end": size, "halvings": halvings,
            "batches": batches, "rows_per_stage": continued, "domains": domains,
            "longest_response": max(len(r) for r in responses)}
    return out, meta


def write_rollouts(rows: Sequence[dict[str, Any]], out: Path, tokenizer: Any, generate: Generate, settings: dict[str, Any],
                   chunk: int = 512, batch_size: int = 96, segment: int = 512, segments: int = 2,
                   hours: float | None = None, max_chunks: int | None = None, peak: Callable[[], float | None] | None = None,
                   log: Callable[[str], None] = print) -> dict[str, Any]:
    """Write the chunks of ``rows`` that are missing, in order, until done, ``max_chunks`` new chunks are written,
    or the next chunk would end after ``hours`` (judged by the slowest chunk so far, plus 15%). Returns why it
    ended and how many chunks exist."""
    from chat_vpa.e1_common import chat_ids
    from chat_vpa.e1_rollouts import chunk_paths

    refuse_sealed(row["id"] for row in rows)
    out.mkdir(parents=True, exist_ok=True)
    chunks = -(-len(rows) // chunk)
    settings = {**settings, "count": len(rows), "chunk": chunk, "chunks": chunks, "segment": segment,
                "segments": segments, "max_new_tokens": segment * segments, "first_id": rows[0]["id"],
                "last_id": rows[-1]["id"]}
    previous = out / "writer.json"
    if previous.exists():
        before = json.loads(previous.read_text(encoding="utf-8"))
        changed = {k: (before.get(k), v) for k, v in settings.items() if before.get(k) != v}
        if changed:
            raise SystemExit(f"{out} was written with other settings: {changed}")
    else:
        write_json(previous, {"what": "E2's rollouts (docs/e2.md, Section 5.4), measured", **settings,
                              "batch_size": batch_size, "decoding": "greedy, the model's own generate, in two stages",
                              "prompt": "one user turn in the chat template, no system prompt"})
    todo = [k for k in range(chunks) if not chunk_paths(out, k)[1].exists()]
    start, slowest, written, reason = time.perf_counter(), 0.0, 0, "all chunks are written"
    for k in todo:
        if max_chunks is not None and written >= max_chunks:
            reason = f"stopped after {max_chunks} new chunk(s)"
            break
        elapsed = time.perf_counter() - start
        if hours is not None and written and elapsed + 1.15 * slowest > hours * 3600:
            reason = f"stopped at the time budget of {hours:g} h"
            break
        part = rows[k * chunk:(k + 1) * chunk]
        ids = [chat_ids(tokenizer, r["prompt"]) for r in part]
        began = time.perf_counter()
        records, meta = two_stage_chunk(part, ids, batch_size, generate, segment, segments, log)
        slowest = max(slowest, time.perf_counter() - began)
        if peak is not None:
            meta["peak_memory_gib"] = peak()
        data, info = chunk_paths(out, k)
        tmp = data.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            for record in records:
                text = tokenizer.decode(record["response_ids"], skip_special_tokens=True)
                handle.write(json.dumps({**record, "text": text}, ensure_ascii=False) + "\n")
        tmp.replace(data)
        write_json(info, {**meta, "chunk": k, "first_number": part[0].get("number", k * chunk),
                          "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
        written += 1
        log(f"chunk {k + 1} of {chunks}: {meta['prompts']} rollouts, {meta['response_tokens']} response tokens in "
            f"{meta['seconds']:.0f} s ({meta['prompts'] / meta['seconds']:.2f} rollouts/s, "
            f"{meta['response_tokens'] / meta['seconds']:.0f} tokens/s), stages {meta['rows_per_stage']}, "
            f"{meta['budget_stops']} at the budget")
    done = sum(chunk_paths(out, k)[1].exists() for k in range(chunks))
    return {"reason": reason, "chunks_written": done, "chunks": chunks, "new_chunks": written}


def summarize(out: Path) -> dict[str, Any]:
    """The chunks written so far, added up."""
    writer = json.loads((out / "writer.json").read_text(encoding="utf-8"))
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("chunk-*.json"))]
    done, seconds = sum(m["prompts"] for m in metas), sum(m["seconds"] for m in metas)
    tokens = sum(m["response_tokens"] for m in metas)
    domains: dict[str, int] = {}
    for m in metas:
        for name, value in (m.get("domains") or {}).items():
            domains[name] = domains.get(name, 0) + int(value)
    return {"chunks_written": len(metas), "chunks": writer["chunks"], "rollouts": done, "of": writer["count"],
            "max_new_tokens": writer["max_new_tokens"], "response_tokens": tokens,
            "mean_response_tokens": tokens / done if done else None,
            "mean_prompt_tokens": sum(m["prompt_tokens"] for m in metas) / done if done else None,
            "budget_stops": sum(m["budget_stops"] for m in metas),
            "continued_past_the_first_stage": sum(sum(m.get("rows_per_stage", [])[1:2]) for m in metas),
            "seconds": seconds, "rollouts_per_second": done / seconds if seconds else None,
            "response_tokens_per_second": tokens / seconds if seconds else None, "domains": domains,
            "halvings": sum(m["halvings"] for m in metas),
            "peak_memory_gib": max((m.get("peak_memory_gib") or 0.0 for m in metas), default=None)}


def summary_line(s: dict[str, Any]) -> str:
    return (f"{s['rollouts']} of {s['of']} rollouts in {s['chunks_written']} of {s['chunks']} chunks (budget "
            f"{s['max_new_tokens']} new tokens); by domain {s['domains']}; mean prompt {s['mean_prompt_tokens'] or 0:.0f} "
            f"and response {s['mean_response_tokens'] or 0:.1f} tokens; {s['continued_past_the_first_stage']} went to "
            f"the second stage and {s['budget_stops']} reached the budget; measured {s['rollouts_per_second'] or 0:.2f} "
            f"rollouts/s ({s['response_tokens_per_second'] or 0:.0f} response tokens/s) over {s['seconds'] / 3600:.2f} h, "
            f"peak {s['peak_memory_gib']} GiB, {s['halvings']} halvings of the batch")


def _rollouts(args: argparse.Namespace) -> int:
    import torch

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, load_target
    from chat_vpa.e1_rollouts import greedy_batch, stop_ids_of

    rows = read_rows(args.prompts, args.limit)
    refuse_sealed(row["id"] for row in rows)
    device = resolve_device(args.device)
    model, tokenizer = load_target(args.model, args.dtype, device)
    stops = stop_ids_of(model)

    def generate(batch: list[list[int]], new_tokens: int) -> list[tuple[list[int], int | None]]:
        return greedy_batch(model, tokenizer, batch, new_tokens, stops)

    def peak() -> float | None:
        if device.type != "cuda":
            return None
        value = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        torch.cuda.reset_peak_memory_stats(device)
        return value

    settings = {"prompts": str(args.prompts), "prompts_sha256": file_sha256(args.prompts), "limit": args.limit,
                "dtype": args.dtype, "model": str(args.model), "stop_ids": stops}
    result = write_rollouts(rows, args.out, tokenizer, generate, settings, args.chunk, args.batch_size, args.segment,
                            args.segments, args.hours, args.max_chunks, peak, lambda text: print(text, flush=True))
    summary = {**summarize(args.out), **result, "environment": environment(device, args.dtype)}
    write_json(args.out / "summary.json", summary)
    print(f"{result['reason']}: {summary_line(summary)}")
    if summary["rollouts"] < args.min_rollouts:
        print(f"only {summary['rollouts']} rollouts are written, fewer than --min-rollouts {args.min_rollouts}", flush=True)
        return 4
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2: the prompts and the target's own greedy rollouts", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prompts", help="the training mix, the held-out set and the sealed test set")
    q.add_argument("--ultrachat", nargs="+", default=[], help="UltraChat-200K train_sft parquet files")
    q.add_argument("--dolly", type=Path, default=None, help="databricks-dolly-15k.jsonl")
    q.add_argument("--code-alpaca", type=Path, default=None, help="code_alpaca_20k.json")
    q.add_argument("--no-robots", nargs="+", default=[], help="No Robots' test parquet file(s): the sealed test set")
    q.add_argument("--dev", type=Path, default=None, help="the development prompts (kept out of the mix)")
    q.add_argument("--count", type=int, default=24_000)
    q.add_argument("--held-out", type=int, default=256)
    q.add_argument("--max-chars", type=int, default=4000)
    q.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rollouts", help="write the chunks that are missing")
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--prompts", type=Path, required=True)
    r.add_argument("--limit", type=int, default=None, help="the first LIMIT prompts of the file")
    r.add_argument("--segment", type=int, default=512)
    r.add_argument("--segments", type=int, default=2)
    r.add_argument("--chunk", type=int, default=512)
    r.add_argument("--batch-size", type=int, default=96)
    r.add_argument("--hours", type=float, default=None, help="end before a chunk that would not fit")
    r.add_argument("--max-chunks", type=int, default=None)
    r.add_argument("--min-rollouts", type=int, default=1, help="exit with status 4 if fewer rollouts exist at the end")
    r.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    r.add_argument("--device", default="auto")
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summary", help="add up the chunks written so far")
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == "prompts":
        return _prompts(args)
    if args.command == "rollouts":
        return _rollouts(args)
    summary = summarize(args.out)
    write_json(args.out / "summary.json", summary)
    print(summary_line(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
