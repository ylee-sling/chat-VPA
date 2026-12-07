# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""llama.cpp's server as E2 Track 2's engine (chat_vpa/e2_qat_engine.py): its command lines, its requests, and the
parsers of what it counts, on lines printed by llama.cpp b13002 itself (common/speculative.cpp's statistics line,
tools/server/server-task.cpp's Prometheus text)."""

from __future__ import annotations

from pathlib import Path

import pytest

from chat_vpa.e2_qat_engine import ServerConfig, command, parse_metrics, parse_statistics, request_body

# Two consecutive statistics lines of a dry-run server (build 13002, the MTP drafter at G = 4), as written to its log.
STATISTICS_LOG = """\
0.00.511.953 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1      5      5, #gen drafts =      5, \
#acc drafts =     1, #gen tokens =     20, #acc tokens =     1, #mean acc len = 1.20, #acc rate/pos = (0.200), \
dur(b,g,a) = 0.033, 2.535, 0.004 ms
0.00.512.100 I srv  log_server_r: done request: POST /completion 127.0.0.1 200
0.00.613.706 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    3     94     94, #gen drafts =     94, \
#acc drafts =     9, #gen tokens =    370, #acc tokens =    12, #mean acc len = 1.13, #acc rate/pos = (0.096, 0.021, \
0.011), dur(b,g,a) = 0.097, 37.405, 0.023 ms
0.00.613.800 I spec common_specu: statistics      draft-dflash: #calls(b,g,a) =    1      1      1, #gen drafts =      1, \
#acc drafts =     0, #gen tokens =      4, #acc tokens =     0, dur(b,g,a) = 0.001, 0.002, 0.003 ms
"""

# The Prometheus text as server-task.cpp formats it (HELP and TYPE lines, then the value; the labelled counter).
METRICS = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 120
# HELP llamacpp:n_decode_total Total number of llama_decode() calls
# TYPE llamacpp:n_decode_total counter
llamacpp:n_decode_total 61
# HELP llamacpp:spec_decode_num_drafts_total Number of speculative draft verifications
# TYPE llamacpp:spec_decode_num_drafts_total counter
llamacpp:spec_decode_num_drafts_total 57
# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position
# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 9
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 2
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 1
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="3"} 0
"""


def test_statistics_lines_are_read_in_order_and_by_kind() -> None:
    lines = parse_statistics(STATISTICS_LOG)
    assert len(lines) == 2
    assert lines[0] == {"begin": 1.0, "draft": 5.0, "accept": 5.0, "gen_drafts": 5.0, "acc_drafts": 1.0,
                        "gen_tokens": 20.0, "acc_tokens": 1.0, "t_begin": 0.033, "t_draft": 2.535, "t_accept": 0.004}
    assert lines[1]["draft"] == 94.0 and lines[1]["gen_tokens"] == 370.0 and lines[1]["t_draft"] == 37.405
    assert len(parse_statistics(STATISTICS_LOG, kind="draft-dflash")) == 1


def test_metrics_are_read_with_the_per_position_counter() -> None:
    metrics = parse_metrics(METRICS)
    assert metrics["spec_decode_num_drafts_total"] == 57.0
    assert metrics["n_decode_total"] == 61.0 and metrics["prompt_tokens_total"] == 120.0
    assert metrics["accepted_per_position"] == [9.0, 2.0, 1.0, 0.0]
    assert parse_metrics("")["accepted_per_position"] == []


def test_command_lines() -> None:
    plain = ServerConfig(binary_dir="/b", target="/m.gguf", threads=4, context=2048)
    args = command(plain, 8080, Path("/log"))
    assert args[0] == "/b/llama-server"
    for flag, value in (("-m", "/m.gguf"), ("-c", "2048"), ("-np", "1"), ("-cram", "0"), ("-ctxcp", "0"),
                        ("-fit", "off"), ("-fa", "off"), ("-lv", "4"), ("--port", "8080"), ("--log-file", "/log"),
                        ("-t", "4"),
                        ("-tb", "4")):
        assert args[args.index(flag) + 1] == value
    assert "--metrics" in args and "-md" not in args and "-ngl" not in args
    draft = ServerConfig(binary_dir="/b", target="/m.gguf", drafter="/d.gguf", g=3, synth="reject", gpu=True)
    args = command(draft, 1, Path("/log"))
    for flag, value in (("-md", "/d.gguf"), ("--spec-type", "draft-mtp"), ("--spec-draft-n-max", "3"),
                        ("--spec-draft-n-min", "0"), ("--spec-draft-p-min", "0"), ("-ngl", "999"),
                        ("--spec-draft-ngl", "all"), ("--spec-synth-rates", "0,0,0")):
        assert args[args.index(flag) + 1] == value
    accept = ServerConfig(binary_dir="/b", target="/m.gguf", drafter="/d.gguf", g=2, synth="accept")
    assert command(accept, 1, Path("/log"))[-2:] == ["--spec-synth-rates", "1,1"]


def test_server_config_refuses_inconsistent_cells() -> None:
    with pytest.raises(ValueError):
        ServerConfig(binary_dir="/b", target="/m", drafter="/d")              # a drafter needs G
    with pytest.raises(ValueError):
        ServerConfig(binary_dir="/b", target="/m", g=2)                       # G needs a drafter
    with pytest.raises(ValueError):
        ServerConfig(binary_dir="/b", target="/m", drafter="/d", g=2, synth="half")
    with pytest.raises(ValueError):
        ServerConfig(binary_dir="/b", target="/m", synth="accept")


def test_request_is_greedy_on_token_ids_without_a_prompt_cache() -> None:
    body = request_body([2, 105, 7], 64)
    assert body["prompt"] == [2, 105, 7] and body["n_predict"] == 64
    assert body["samplers"] == ["top_k"] and body["top_k"] == 1 and body["temperature"] == 0.0
    assert body["cache_prompt"] is False and body["return_tokens"] is True and body["stream"] is False
