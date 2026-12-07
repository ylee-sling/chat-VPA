# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_data.py -- the prompts of E2 Track 2's Stage 1 (``docs/e2_qat.md``, Section 5.2; T6): a bilingual mix whose
responses are the deployed target's own greedy rollouts (``e2_qat_rollouts``).

    python -m chat_vpa.e2_qat_data prompts --data RUN/data.json --ifeval ... --ifeval-ko ... --out RUN/prompts
    python -m chat_vpa.e2_qat_data prompts --ultrachat ASSETS/data/ultrachat_200k_train/data/train_sft-*.parquet \\
        --dolly ASSETS/e2/dolly/databricks-dolly-15k.jsonl --code-alpaca ASSETS/e2/code_alpaca/code_alpaca_20k.json \\
        --kocommercial ASSETS/data/kocommercial/data/*.parquet --kullm ASSETS/data/kullm-v2/kullm-v2.jsonl \\
        --ifeval ASSETS/ifeval/instruction_following_eval/data/input_data.jsonl \\
        --ifeval-ko ASSETS/data/ifeval_ko/data/*.parquet --count 30000 --held-out 256 --out RUN/prompts

**The sources.** English, E2's three (``docs/e2.md`` on ``e2-dflash``, 5.1): UltraChat-200K ``train_sft`` (the
first user turn of a row, E1's reader), databricks-dolly-15k (the instruction, then its context) and CodeAlpaca-20k
(the instruction, then its input). Korean (T6): KoCommercial-Dataset (the instruction, then its input) and kullm-v2
without its Dolly part (its rows whose ``id`` names Dolly, ``dolly_{idx}``; the instruction, then its input). A
row qualifies if its prompt is not blank and has at most ``MAX_CHARS`` characters (English 4,000, E2's rule; Korean
2,000, about as many tokens), and is not the text of a development prompt (below). Each source's qualifying rows
are taken in an order of their own, a permutation seeded by the source's name (``random.Random("0:<source>")``),
so that a file that groups its rows by origin (as kullm-v2's ids suggest) gives a sample of all of them; every
count of what was left out covers the whole source.

**The mix (T6).** 45% English at E2's 40/30/30 (chat 18%, instruction 13.5%, code 13.5%), 45% Korean (22.5% from
each source) and 10% format directives, half English and half Korean: a prompt of the same sources (English: chat,
instruction and code in turn; Korean: the two in turn) with a directive appended (English: E2's twelve, ``docs/e2.md``
D4, and one that asks for Korean; code prompts: E2's four; Korean: the twelve written for this file, and one that
asks for English), each directive domain taking its list in turn. The domains are interleaved by E2's deficit rule
(``interleave``), so every prefix of the mix holds the registered shares: the rollout writer may stop at its time
budget, and what it wrote is still the mix.

**Disjoint from the development pair, blind to the sealed sets.** A prompt whose text (whitespace normalised) is an
IFEval or IFEval-Ko prompt is left out and counted. The sealed sets (No Robots, KITE, KoMT-Bench; T6) are opened
nowhere in Stage 1: they are other sources than every training prompt, which keeps them disjoint, and no text of
theirs is compared. The rows of each source that the mix took are recorded (``prompts.jsonl``), so a later held-out
set drawn from the same sources can avoid them.

The first ``--held-out`` prompts of the mix are the held-out set of the training curves (ids ``e2-qat-heldout/``);
the rest train (ids ``e2-qat-train/``). ``manifest.json`` records the counts by domain and language, what each
source left out and why, every source file's sha256 and the directives.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

__all__ = ["CODE_DIRECTIVES", "DOMAINS", "EN_DIRECTIVES", "KO_DIRECTIVES", "LANGUAGE", "MAX_CHARS", "SHARES",
           "build_mix", "code_alpaca_prompts", "dev_texts", "directive_for", "dolly_prompts", "interleave",
           "kocommercial_prompts", "kullm_prompts", "load_source", "normalise", "read_rows", "ultrachat_prompts"]

# Domain -> share of the mix (T6: 45 / 45 / 10). English keeps E2's 40 / 30 / 30 inside its 45.
SHARES: dict[str, float] = {
    "en-chat": 0.18, "en-instruction": 0.135, "en-code": 0.135,
    "ko-kocommercial": 0.225, "ko-kullm": 0.225,
    "directive-en": 0.05, "directive-ko": 0.05,
}
# Domain -> the sources it draws from, in turn.
DOMAINS: dict[str, tuple[str, ...]] = {
    "en-chat": ("ultrachat",), "en-instruction": ("dolly",), "en-code": ("code_alpaca",),
    "ko-kocommercial": ("kocommercial",), "ko-kullm": ("kullm",),
    "directive-en": ("ultrachat", "dolly", "code_alpaca"), "directive-ko": ("kocommercial", "kullm"),
}
LANGUAGE = {"ultrachat": "en", "dolly": "en", "code_alpaca": "en", "kocommercial": "ko", "kullm": "ko"}
MAX_CHARS = {"en": 4_000, "ko": 2_000}
SEED = 0

# E2's directives (docs/e2.md, D4; chat_vpa/e2_data.py on e2-dflash), and one that asks for Korean.
EN_DIRECTIVES: tuple[str, ...] = (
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
    "Answer in Korean.",
)
CODE_DIRECTIVES: tuple[str, ...] = (
    "Return only the code, in one fenced code block.",
    'Respond with a JSON object with the keys "code" and "explanation".',
    "Add a short docstring and type hints, and show one usage example.",
    'After the code, give its time and space complexity as JSON with the keys "time" and "space".',
)
# The Korean counterparts, as escapes (the repository holds no Korean characters). In English, in order: a numbered
# list; one JSON object and nothing else; exactly three short paragraphs; a Markdown table; JSON with the keys
# "answer" and "reasoning"; bullet points, at most five; a one-sentence summary first, then details under Markdown
# headings; a JSON array of strings; within 200 characters; a step-by-step guide; YAML; a last line that begins
# with 'Summary:' (in Korean); and: answer in English.
KO_DIRECTIVES: tuple[str, ...] = (
    "\ubc88\ud638\ub97c \ub9e4\uae34 \ubaa9\ub85d\uc73c\ub85c \ub2f5\ud558\uc138\uc694.",
    "\ub2e4\ub978 \uc124\uba85 \uc5c6\uc774 JSON \uac1d\uccb4 \ud558\ub098\ub9cc\uc73c\ub85c \ub2f5"
    "\ud558\uc138\uc694.",
    "\uc815\ud655\ud788 \uc138 \uac1c\uc758 \uc9e7\uc740 \ubb38\ub2e8\uc73c\ub85c \ub2f5\ud558\uc138\uc694.",
    "\ub2f5\uc744 \ub9c8\ud06c\ub2e4\uc6b4 \ud45c\ub85c \uc815\ub9ac\ud558\uc138\uc694.",
    "\"answer\"\uc640 \"reasoning\" \ud0a4\ub97c \uac00\uc9c4 JSON\uc73c\ub85c \ub2f5\ud558\uc138\uc694.",
    "\uae00\uba38\ub9ac \uae30\ud638\ub97c \uc0ac\uc6a9\ud558\ub418, \ub2e4\uc12f \uac1c\ub97c "
    "\ub118\uc9c0 \uc54a\uac8c \ud558\uc138\uc694.",
    "\uba3c\uc800 \ud55c \ubb38\uc7a5\uc73c\ub85c \uc694\uc57d\ud55c \ub2e4\uc74c, \ub9c8\ud06c"
    "\ub2e4\uc6b4 \uc81c\ubaa9\uc744 \ubd99\uc5ec \uc790\uc138\ud788 \uc124\uba85\ud558\uc138\uc694.",
    "\uacb0\uacfc\ub97c \ubb38\uc790\uc5f4 JSON \ubc30\uc5f4\ub85c \ubc18\ud658\ud558\uc138\uc694.",
    "200\uc790 \uc774\ub0b4\ub85c \ub2f5\ud558\uc138\uc694.",
    "\ub2e8\uacc4\ubcc4 \uc548\ub0b4\uc11c \ud615\uc2dd\uc73c\ub85c \ub2f5\ud558\uc138\uc694.",
    "YAML \ud615\uc2dd\uc73c\ub85c \ub2f5\ud558\uc138\uc694.",
    "\ub9c8\uc9c0\ub9c9 \uc904\uc740 '\uc694\uc57d:'\uc73c\ub85c \uc2dc\uc791\ud558\uac8c \ud558\uc138\uc694.",
    "\uc601\uc5b4\ub85c \ub2f5\ud558\uc138\uc694.",
)


def normalise(text: str) -> str:
    return " ".join(str(text).split())


def _join(first: Any, second: Any) -> str:
    first, second = str(first or "").strip(), str(second or "").strip()
    return f"{first}\n\n{second}" if first and second else first or second


# ---------------------------------------------------------------------------------------------
# The sources: (source id, prompt) in file order
# ---------------------------------------------------------------------------------------------

def ultrachat_prompts(paths: Sequence[str | Path]) -> Iterator[tuple[str, str]]:
    """UltraChat-200K ``train_sft``: the first user turn of every row (E1's reader), files in name order."""
    from chat_vpa.e1_prompts import first_turns

    for prompt_id, prompt in first_turns(sorted(str(p) for p in paths)):
        yield f"ultrachat/train_sft/{prompt_id}", prompt or ""


def dolly_prompts(path: str | Path) -> Iterator[tuple[str, str]]:
    """databricks-dolly-15k: the instruction, then its context."""
    with open(path, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                row = json.loads(line)
                yield f"dolly/{index}", _join(row.get("instruction"), row.get("context"))


def code_alpaca_prompts(path: str | Path) -> Iterator[tuple[str, str]]:
    """CodeAlpaca-20k: the instruction, then its input."""
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    for index, row in enumerate(rows):
        yield f"code_alpaca/{index}", _join(row.get("instruction"), row.get("input"))


def kocommercial_prompts(paths: Sequence[str | Path]) -> Iterator[tuple[str, str]]:
    """KoCommercial-Dataset: the instruction, then its input (if the file has that column), files in name order."""
    import pyarrow.parquet as pq

    index = 0
    for path in sorted(str(p) for p in paths):
        table = pq.ParquetFile(path)
        names = set(table.schema_arrow.names)
        if "instruction" not in names:
            raise SystemExit(f"{path} has no 'instruction' column (it has {sorted(names)})")
        columns = ["instruction"] + (["input"] if "input" in names else [])
        for batch in table.iter_batches(batch_size=4_096, columns=columns):
            instructions = batch.column("instruction").to_pylist()
            extras = batch.column("input").to_pylist() if "input" in columns else [None] * len(instructions)
            for instruction, extra in zip(instructions, extras, strict=True):
                yield f"kocommercial/{index}", _join(instruction, extra)
                index += 1


class KullmReader:
    """kullm-v2 without its Dolly part: the instruction, then its input, of every row whose ``id`` does not name
    Dolly (the file's ids are ``alpaca_{idx}``, ``dolly_{idx}`` and ``vicuna_{idx}``); ``skipped`` counts the rows
    left out, ``origins`` the rows of each origin read."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.skipped = 0
        self.origins: dict[str, int] = {}

    def __iter__(self) -> Iterator[tuple[str, str]]:
        with open(self.path, encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                origin = str(row.get("id", "")).lower().split("_")[0]
                self.origins[origin] = self.origins.get(origin, 0) + 1
                if origin.startswith("dolly"):
                    self.skipped += 1
                    continue
                yield f"kullm/{index}", _join(row.get("instruction"), row.get("input"))


def kullm_prompts(path: str | Path) -> KullmReader:
    return KullmReader(path)


def dev_texts(ifeval: str | Path | None, ifeval_ko: Sequence[str | Path] = ()) -> list[str]:
    """Every prompt of the development pair: IFEval's input file and IFEval-Ko's parquet files."""
    texts: list[str] = []
    if ifeval:
        with open(ifeval, encoding="utf-8") as handle:
            texts += [json.loads(line)["prompt"] for line in handle if line.strip()]
    if ifeval_ko:
        import pyarrow.parquet as pq

        for path in sorted(str(p) for p in ifeval_ko):
            texts += [row["prompt"] for row in pq.read_table(path, columns=["prompt"]).to_pylist()]
    return texts


def load_source(name: str, rows: Iterable[tuple[str, str]], exclude: set[str], max_chars: int | None = None,
                seed: int = SEED) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """A source's qualifying rows in their seeded order (module docstring), and the counts of what was read and
    left out. ``exclude`` holds normalised texts (``normalise``)."""
    limit = MAX_CHARS[LANGUAGE[name]] if max_chars is None else max_chars
    kept: list[tuple[str, str]] = []
    counts = {"rows": 0, "blank": 0, "too_long": 0, "dev": 0}
    for source_id, text in rows:
        counts["rows"] += 1
        if not text or not str(text).strip():
            counts["blank"] += 1
        elif len(text) > limit:
            counts["too_long"] += 1
        elif normalise(text) in exclude:
            counts["dev"] += 1
        else:
            kept.append((source_id, text))
    random.Random(f"{seed}:{name}").shuffle(kept)
    counts["qualifying"] = len(kept)
    return kept, counts


# ---------------------------------------------------------------------------------------------
# The mix
# ---------------------------------------------------------------------------------------------

def interleave(shares: dict[str, float], count: int, available: Callable[[str], bool]) -> Iterator[str]:
    """``count`` domain names such that every prefix holds the domains at ``shares``: each place goes to the domain
    furthest below its share (ties in the order of ``shares``). A domain for which ``available`` turns false is
    dropped and the others keep their proportions (E2's rule, ``chat_vpa/e2_data.py`` on ``e2-dflash``)."""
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


def directive_for(domain: str, source: str, number: int) -> str | None:
    """The directive of the ``number``-th prompt of ``domain`` (taken from ``source``): none outside the directive
    domains; Korean prompts take the Korean directives in turn, English code prompts the code ones, other English
    prompts the English ones."""
    if not domain.startswith("directive-"):
        return None
    if LANGUAGE[source] == "ko":
        return KO_DIRECTIVES[number % len(KO_DIRECTIVES)]
    pool = CODE_DIRECTIVES if source == "code_alpaca" else EN_DIRECTIVES
    return pool[number % len(pool)]


def build_mix(sources: dict[str, Sequence[tuple[str, str]]], count: int, shares: dict[str, float] | None = None
              ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The first ``count`` prompts of the mix (module docstring) from each source's rows in their order
    (``load_source``); a missing or exhausted source leaves its domains out and the others keep their
    proportions. Returns the rows and what was counted while building them."""
    shares = dict(shares or SHARES)
    position = dict.fromkeys(sources, 0)
    turn = dict.fromkeys(shares, 0)
    numbers = dict.fromkeys(shares, 0)

    def left(source: str) -> bool:
        return source in sources and position[source] < len(sources[source])

    def available(domain: str) -> bool:
        return any(left(s) for s in DOMAINS[domain])

    rows: list[dict[str, Any]] = []
    for domain in interleave(shares, count, available):
        names = DOMAINS[domain]
        attempt = next(a for a in range(len(names)) if left(names[(turn[domain] + a) % len(names)]))
        source = names[(turn[domain] + attempt) % len(names)]
        turn[domain] = (turn[domain] + attempt + 1) % len(names)
        source_id, text = sources[source][position[source]]
        position[source] += 1
        directive = directive_for(domain, source, numbers[domain])
        numbers[domain] += 1
        rows.append({"number": len(rows), "domain": domain, "source": source, "lang": LANGUAGE[source],
                     "source_id": source_id, "directive": directive,
                     "prompt": text if directive is None else f"{text.rstrip()}\n\n{directive}"})
    info = {"count": len(rows), "shares": shares,
            "by_domain": {d: sum(r["domain"] == d for r in rows) for d in shares},
            "by_language": {lang: sum(r["lang"] == lang for r in rows) for lang in ("en", "ko")},
            "with_directive": sum(r["directive"] is not None for r in rows),
            "missing_sources": sorted(set(LANGUAGE) - set(sources)), "taken": dict(position)}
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
    return rows


def _from_data(args: argparse.Namespace) -> None:
    """The sources' files from ``data.json`` (``e2_qat_stage1 data``) where the command line names none."""
    if args.data is None:
        return
    files = json.loads(Path(args.data).read_text())["files"]
    for name, many in (("ultrachat", True), ("dolly", False), ("code_alpaca", False), ("kocommercial", True),
                       ("kullm", False)):
        if getattr(args, name) or not files.get(name):
            continue
        paths = [Path(f) for f in files[name]]
        if not many and len(paths) != 1:
            raise SystemExit(f"{args.data} names {len(paths)} files for {name}, not one: {paths}")
        setattr(args, name, paths if many else paths[0])


def prompts(args: argparse.Namespace) -> dict[str, Any]:
    from chat_vpa.e1_common import file_sha256, write_json

    _from_data(args)
    readers: dict[str, tuple[Callable[[], Iterable[tuple[str, str]]], list[str]]] = {}
    kullm = kullm_prompts(args.kullm) if args.kullm else None
    if args.ultrachat:
        readers["ultrachat"] = (lambda: ultrachat_prompts(args.ultrachat), [str(p) for p in args.ultrachat])
    if args.dolly:
        readers["dolly"] = (lambda: dolly_prompts(args.dolly), [str(args.dolly)])
    if args.code_alpaca:
        readers["code_alpaca"] = (lambda: code_alpaca_prompts(args.code_alpaca), [str(args.code_alpaca)])
    if args.kocommercial:
        readers["kocommercial"] = (lambda: kocommercial_prompts(args.kocommercial), [str(p) for p in args.kocommercial])
    if kullm is not None:
        readers["kullm"] = (lambda: kullm, [str(args.kullm)])
    if not any(LANGUAGE[s] == "en" for s in readers) or not any(LANGUAGE[s] == "ko" for s in readers):
        raise SystemExit("the mix needs at least one English and one Korean source (T6)")
    dev = dev_texts(args.ifeval, args.ifeval_ko or ())
    exclude = {normalise(t) for t in dev}
    sources, counts = {}, {}
    for name, (read, _) in readers.items():
        sources[name], counts[name] = load_source(name, read(), exclude)
        print(f"  {name}: {counts[name]}", file=sys.stderr, flush=True)
    rows, info = build_mix(sources, args.count + args.held_out)
    if len(rows) <= args.held_out:
        raise SystemExit(f"only {len(rows)} prompts qualify: nothing is left to train on")
    held = [{**r, "id": f"e2-qat-heldout/{r['domain']}/{r['source_id']}"} for r in rows[:args.held_out]]
    train = [{**r, "number": i, "id": f"e2-qat-train/{r['domain']}/{r['source_id']}"}
             for i, r in enumerate(rows[args.held_out:])]
    out = Path(args.out)
    _write_rows(out / "heldout.jsonl", held)
    _write_rows(out / "train.jsonl", train)
    manifest = {"what": "E2 Track 2, Stage 1's prompts (docs/e2_qat.md, Section 5.2)", **info,
                "held_out": len(held), "train": len(train), "seed": SEED, "max_chars": MAX_CHARS, "sources": counts,
                "kullm_dolly_rows_left_out": kullm.skipped if kullm is not None else None,
                "kullm_origins": kullm.origins if kullm is not None else None,
                "dev": {"ifeval": str(args.ifeval) if args.ifeval else None,
                        "ifeval_ko": [str(p) for p in args.ifeval_ko or ()], "prompts": len(dev)},
                "sealed": "No Robots, KITE and KoMT-Bench are not opened by Stage 1 (T6)",
                "directives": {"en": list(EN_DIRECTIVES), "code": list(CODE_DIRECTIVES), "ko": list(KO_DIRECTIVES)},
                "files": {name: {Path(f).name: file_sha256(f) for f in sorted(paths)}
                          for name, (_, paths) in readers.items()},
                "sha256": {"train.jsonl": file_sha256(out / "train.jsonl"),
                           "heldout.jsonl": file_sha256(out / "heldout.jsonl")}}
    write_json(out / "manifest.json", manifest)
    print(f"{out}: {len(train)} training and {len(held)} held-out prompts; by domain {info['by_domain']}; "
          f"{info['with_directive']} with a directive; kullm's Dolly rows left out: "
          f"{manifest['kullm_dolly_rows_left_out']}; missing sources: {info['missing_sources'] or 'none'}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Track 2, Stage 1: the prompts", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prompts")
    s.add_argument("--data", type=Path, default=None, help="data.json (e2_qat_stage1 data): the sources' files")
    s.add_argument("--ultrachat", nargs="*", type=Path, default=None)
    s.add_argument("--dolly", type=Path, default=None)
    s.add_argument("--code-alpaca", type=Path, default=None)
    s.add_argument("--kocommercial", nargs="*", type=Path, default=None)
    s.add_argument("--kullm", type=Path, default=None)
    s.add_argument("--ifeval", type=Path, default=None, help="IFEval's input_data.jsonl (the development pair)")
    s.add_argument("--ifeval-ko", nargs="*", type=Path, default=None, help="IFEval-Ko's parquet files")
    s.add_argument("--count", type=int, default=30_000)
    s.add_argument("--held-out", type=int, default=256)
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "prompts":
        prompts(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
