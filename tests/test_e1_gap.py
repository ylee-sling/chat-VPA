# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""The gap between the static simulation and the engine (``chat_vpa.e1_gap``, docs/e1.md Section 11.18): LiteRT-LM's
sliding window by hand; the conventions against the drafter's loop written out by hand (the query at q - 1, the W
keys, the cache in 8 bits by numpy); the scales of the cache inputs by layer type; the rotation against
Transformers' rotary embedding at two positions; the fold against the query it should give (exact where the query
norm's weights are equal on the turned pairs, a positive factor per query otherwise) and the folded directory
byte for byte; the counts and the calibration against ``choice_hits`` and ``e1_static.calibrate`` under the hook;
the engine's log, rounds and summary by hand; the rules W1 to W4 by hand. With ``CHAT_VPA_LITERT=PYTHON:MODEL`` (an
interpreter of LiteRT-LM 0.20 and a .litertlm file with a drafter) the engine command runs end to end."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4AssistantForCausalLM"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4 drafter", allow_module_level=True)

from test_e1_count import table  # noqa: E402,F401  (a decode table of the tiny target)
from test_e1_measure import tiny  # noqa: E402,F401  (the tiny target, drafters a1 and a2, prompts)
from test_e1_static import _ranges, _rollouts  # noqa: E402

from chat_vpa import e1_gap as gap  # noqa: E402
from chat_vpa import e1_train as tr  # noqa: E402
from chat_vpa.e1_p3_route import read_safetensors_raw  # noqa: E402
from chat_vpa.e1_static import static_activations  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# The tiny target stores keys and values for its KV-sharing layers in layers 2 (full) and 3 (sliding).
KV_LAYERS = {"full_attention": 2, "sliding_attention": 3}
SCALES = {"full_attention": {"k": 0.004, "v": 0.006}, "sliding_attention": {"k": 0.005, "v": 0.003}}


def _ranges_with_cache(scales=SCALES):
    ranges = _ranges()
    ranges["inputs"] = [{"subgraph": 0, "tensor": 1, "name": "mtp_drafter_input_pos:0", "type": "INT32"}]
    for layer_type, layer in KV_LAYERS.items():
        for side in ("k", "v"):
            ranges["inputs"].append({"subgraph": 0, "tensor": 2, "name": f"mtp_drafter_kv_cache_{side}_{layer}:0",
                                     "type": "INT8", "scale": [scales[layer_type][side]], "zero_point": [0],
                                     "dimension": 0})
    return ranges


def _models(tiny):  # noqa: F811
    target = transformers.Gemma4ForConditionalGeneration.from_pretrained(tiny / "model", dtype=torch.float32).eval()
    drafter = transformers.Gemma4AssistantForCausalLM.from_pretrained(tiny / "a1", dtype=torch.float32).eval()
    return target, drafter


def _batch(tiny, count=2, length=12):  # noqa: F811
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny / "model")
    generator = torch.Generator().manual_seed(3)
    records = [{"id": f"r{i}", "prompt_ids": [2] + torch.randint(6, 200, (3 + 2 * i,), generator=generator).tolist(),
                "response_ids": torch.randint(6, 200, (length,), generator=generator).tolist(), "stop_id": None}
               for i in range(count)]
    examples, _ = tr.prepare(records)
    return tr.collate(examples, tokenizer.pad_token_id or 0)


def _by_hand(drafter, states, batch, depths, offset, window_keys, kv=None):
    """The drafter unrolled over ``depths`` on the accepted path (as ``e1_train.a2_hidden`` computes), written out:
    the query at q + ``offset``, every key before q in full attention and the ``window_keys`` before q in sliding
    attention, the keys and values ``kv`` (default: the target's)."""
    hidden, target_kv, embeds = states
    kv = target_kv if kv is None else kv
    positions, valid = tr.query_positions(batch)
    keys = torch.arange(hidden.shape[1])
    q = positions[..., None]
    full = (keys < q)[:, None]
    sliding = ((keys < q) & (keys >= q - window_keys))[:, None]
    masks = tr.attention_masks(full, sliding, drafter.model.config._attn_implementation, hidden.dtype)
    previous = hidden.gather(1, (positions - 1).clamp(min=0)[..., None].expand(-1, -1, hidden.shape[-1]))
    out = []
    for k in range(1, depths + 1):
        index = (positions + k - 1).clamp(0, embeds.shape[1] - 1)
        token = embeds.gather(1, index[..., None].expand(-1, -1, embeds.shape[-1]))
        x = drafter.pre_projection(torch.cat([token, previous], dim=-1))
        last = drafter.model(input_ids=None, inputs_embeds=x, attention_mask=masks, position_ids=positions + offset,
                             shared_kv_states=kv, use_cache=False).last_hidden_state
        out.append(last)
        previous = drafter.post_projection(last)
    return torch.stack(out, dim=2)


def test_litert_window_drops_the_one_far_key():
    window, q = 3, torch.tensor([[2, 5, 6]])
    full, sliding = tr.visibility(q, keys=8, window=window)
    assert sliding[0, 0, 1].nonzero().flatten().tolist() == [1, 2, 3, 4]          # the trainer's W + 1 before q
    narrowed = gap._litert_window(sliding, q, window)
    assert narrowed[0, 0, 1].nonzero().flatten().tolist() == [2, 3, 4]            # LiteRT-LM's W before q
    assert narrowed[0, 0, 0].nonzero().flatten().tolist() == [0, 1]                # nothing to drop near the start
    assert narrowed[0, 0, 2].nonzero().flatten().tolist() == [3, 4, 5]
    floats = torch.zeros(sliding.shape).masked_fill(~sliding, -1e9)
    out = gap._litert_window(floats, q, window)
    assert torch.equal(out == 0, narrowed) and float(out.min()) == torch.finfo(torch.float32).min


def test_the_litert_convention_is_the_drafter_at_q_minus_one_with_w_sliding_keys(tiny):  # noqa: F811
    target, drafter = _models(tiny)
    batch = _batch(tiny)
    with torch.no_grad():
        states = tr.target_states(target, batch)
        plain, _, _ = tr.a2_hidden(drafter, states, batch, 3)
        same = gap.convention("transformers").install(drafter)
        unchanged, _, _ = tr.a2_hidden(drafter, states, batch, 3)
        same.remove()
        handle = gap.convention("lt").install(drafter)
        litert, _, _ = tr.a2_hidden(drafter, states, batch, 3)
        handle.remove()
        window = int(drafter.config.get_text_config().sliding_window)
        hand = _by_hand(drafter, states, batch, 3, offset=-1, window_keys=window)
        transformers_hand = _by_hand(drafter, states, batch, 3, offset=0, window_keys=window + 1)
    assert torch.equal(unchanged, plain)
    torch.testing.assert_close(plain, transformers_hand, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(litert, hand, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(litert, plain, rtol=1e-3, atol=1e-4)              # the position matters
    with torch.no_grad():                                                       # the hook came off
        again, _, _ = tr.a2_hidden(drafter, states, batch, 3)
    assert torch.equal(again, plain)


def test_the_engines_cache_is_the_keys_and_values_in_8_bits(tiny):  # noqa: F811
    target, drafter = _models(tiny)
    batch = _batch(tiny)
    rule = gap.convention("lt+kv", SCALES)
    seen = []
    with torch.no_grad():
        states = tr.target_states(target, batch)
        handle = rule.install(drafter)
        spy = drafter.model.register_forward_pre_hook(
            lambda _m, _a, kwargs: seen.append(kwargs["shared_kv_states"]), with_kwargs=True)
        out, _, _ = tr.a2_hidden(drafter, states, batch, 2)
        spy.remove()
        handle.remove()
    assert len(seen) == 2 and seen[0] is seen[1]                    # quantised once per batch, kept for depth 2
    positions, valid = tr.query_positions(batch)
    last_query = torch.where(valid, positions, torch.zeros_like(positions)).max(dim=1).values
    expected = {}
    for layer_type, (keys, values) in states[1].items():
        held = []
        for side, x in (("k", keys), ("v", values)):
            scale = np.float32(SCALES[layer_type][side])
            steps = np.round(x.numpy().astype(np.float32) / scale)             # float32, ties to even, as TFLite's
            held.append(np.clip(steps, -128, 127).astype(np.float32) * scale)  # integers times the scale
            visible = (np.arange(x.shape[2])[None, :] < last_query.numpy()[:, None])
            weight = np.broadcast_to(visible[:, None, :, None], x.shape)
            stats = rule.report()["kv"][f"{layer_type} {side}"]
            assert stats["values"] == int(weight.sum())
            assert stats["clipped"] == pytest.approx(float(((steps > 127) | (steps < -128))[weight].mean()))
            error = (held[-1] - x.numpy())[weight]
            assert stats["relative_error"] == pytest.approx(math.sqrt((error ** 2).sum()
                                                                      / (x.numpy()[weight] ** 2).sum()), rel=1e-5)
            assert stats["max_abs"] == pytest.approx(float(np.abs(x.numpy())[weight].max()))
        expected[layer_type] = tuple(torch.tensor(h, dtype=torch.float32) for h in held)
        for got, want in zip(seen[0][layer_type], expected[layer_type], strict=True):
            assert torch.equal(got, want)
    with torch.no_grad():
        hand = _by_hand(drafter, states, batch, 2, offset=-1,
                        window_keys=int(drafter.config.get_text_config().sliding_window), kv=expected)
    torch.testing.assert_close(out, hand, rtol=1e-5, atol=1e-6)
    assert any(s["clipped"] for s in rule.report()["kv"].values())             # the narrow scales clip some
    with pytest.raises(ValueError, match="needs the scales"):
        gap.convention("lt+kv")
    with pytest.raises(ValueError, match="unknown convention"):
        gap.convention("vllm")


def test_the_cache_scales_are_read_by_the_targets_layer_types():
    types = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"]
    assert gap.kv_scales(_ranges_with_cache(), types) == SCALES
    ranges = _ranges_with_cache()
    ranges["inputs"].append(dict(ranges["inputs"][1]))              # the same input in a second signature: fine
    assert gap.kv_scales(ranges, types) == SCALES
    ranges["inputs"][-1] = {**ranges["inputs"][1], "scale": [0.5]}
    with pytest.raises(ValueError, match="two scales"):
        gap.kv_scales(ranges, types)
    ranges = _ranges_with_cache()
    ranges["inputs"][1]["zero_point"] = [3]
    with pytest.raises(ValueError, match="zero point 0"):
        gap.kv_scales(ranges, types)
    ranges = _ranges_with_cache()
    del ranges["inputs"][-1]
    with pytest.raises(ValueError, match="sliding_attention v"):
        gap.kv_scales(ranges, types)
    with pytest.raises(ValueError, match="the target has 2 layers"):
        gap.kv_scales(_ranges_with_cache(), types[:2])


def test_the_rotation_is_the_rotary_embedding_between_two_positions(tiny):  # noqa: F811
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    _, drafter = _models(tiny)
    generator = torch.Generator().manual_seed(2)
    for layer in drafter.model.layers:
        attention = layer.self_attn
        head_dim = attention.head_dim
        turn = gap.rotation(drafter, attention.layer_type, head_dim, 1)
        assert torch.allclose(turn @ turn.T, torch.eye(head_dim, dtype=turn.dtype), atol=1e-6)
        v = torch.randn(1, 1, 1, head_dim, generator=generator)
        for p in (0, 3, 17):
            at = {}
            for position in (p, p + 1):
                cos, sin = drafter.model.rotary_emb(v[0], torch.tensor([[position]]), attention.layer_type)
                at[position] = apply_rotary_pos_emb(v, cos, sin, unsqueeze_dim=2).flatten().double()
            torch.testing.assert_close(turn @ at[p], at[p + 1], rtol=1e-5, atol=1e-6)


def _queries(attention, rotary, x, position):
    """The attention's query states for hidden states ``x`` [1, 1, d] at ``position``, as its forward computes
    them (projection, query norm, rotary embedding)."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    shape = (1, 1, -1, attention.head_dim)
    q = attention.q_norm(attention.q_proj(x).view(shape))
    cos, sin = rotary(x, torch.tensor([[position]]), attention.layer_type)
    return apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2)[0, 0]


def test_the_fold_gives_at_q_minus_one_the_query_of_q_times_a_positive_factor(tiny):  # noqa: F811
    _, drafter = _models(tiny)
    folded = transformers.Gemma4AssistantForCausalLM.from_pretrained(tiny / "a1", dtype=torch.float32).eval()
    report = gap.fold_queries(folded, 1)
    assert [x["layer_type"] for x in report] == [layer.self_attn.layer_type for layer in drafter.model.layers]
    assert not any(x["exact"] for x in report)                       # the random norm weights differ on the pairs
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for layer, layer_folded, row in zip(drafter.model.layers, folded.model.layers, report, strict=True):
            a, b = layer.self_attn, layer_folded.self_attn
            d, half = a.head_dim, a.head_dim // 2
            gamma = a.q_norm.weight.double()
            turn = gap.rotation(drafter, a.layer_type, d, 1)
            mix = torch.diag(1 / gamma) @ turn @ torch.diag(gamma)
            assert row["mean_norm_ratio"] == pytest.approx(float(torch.trace(mix.T @ mix)) / d)
            for p in (1, 4, 11):
                x = torch.randn(1, 1, drafter.config.get_text_config().hidden_size, generator=generator)
                want = _queries(a, drafter.model.rotary_emb, x, p).double()
                got = _queries(b, folded.model.rotary_emb, x, p - 1).double()
                z = a.q_proj(x).view(-1, d).double()
                factor = z.pow(2).mean(-1).sqrt() / (z @ mix.T).pow(2).mean(-1).sqrt()      # per head
                torch.testing.assert_close(got, want * factor[:, None], rtol=1e-4, atol=1e-5)
                assert bool((factor > 0).all())
            assert torch.equal(a.q_norm.weight, b.q_norm.weight)                             # only q_proj changes
            assert row["turned_pairs"] == int((torch.diagonal(turn)[:half] < 1 - 1e-9).sum())


def test_where_the_norm_is_equal_on_its_pairs_the_fold_is_exact(tiny):  # noqa: F811
    target, drafter = _models(tiny)
    with torch.no_grad():
        for layer in drafter.model.layers:
            w = layer.self_attn.q_norm.weight
            half = w.shape[0] // 2
            w[half:] = w[:half]
    folded = transformers.Gemma4AssistantForCausalLM(drafter.config).eval()
    folded.load_state_dict(drafter.state_dict())
    report = gap.fold_queries(folded, 1)
    assert all(x["exact"] for x in report) and all(x["mean_norm_ratio"] == pytest.approx(1.0) for x in report)
    batch = _batch(tiny)
    shifted = gap.Convention("q - 1, the trainer's window", query_offset=-1)
    with torch.no_grad():
        states = tr.target_states(target, batch)
        want, _, _ = tr.a2_hidden(drafter, states, batch, 3)
        handle = shifted.install(folded)
        got, _, _ = tr.a2_hidden(folded, states, batch, 3)
        handle.remove()
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_the_folded_directory_changes_the_query_projections_only(tiny, tmp_path):  # noqa: F811
    source = tmp_path / "a1-held"
    source.mkdir()
    for path in (tiny / "a1").iterdir():
        (source / path.name).write_bytes(path.read_bytes())
    (source / "extracted.json").write_text("{}")                       # a drafter read out of a LiteRT file
    assert gap.main(["fold", "--drafter", str(source), "--out", str(tmp_path / "fold")]) == 0
    result = json.loads((tmp_path / "fold" / "fold.json").read_text())
    assert result["offset"] == 1 and len(result["layers"]) == 4
    assert (tmp_path / "fold" / "extracted.json").read_text() == "{}" and (tmp_path / "fold" / "fold.md").exists()
    _, before = read_safetensors_raw(next(source.glob("*.safetensors")))
    _, after = read_safetensors_raw(next((tmp_path / "fold").glob("*.safetensors")))
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {f"model.layers.{i}.self_attn.q_proj.weight" for i in range(4)} == set(result["replaced"])
    in_memory = transformers.Gemma4AssistantForCausalLM.from_pretrained(source, dtype=torch.float32).eval()
    gap.fold_queries(in_memory, 1)
    loaded = transformers.Gemma4AssistantForCausalLM.from_pretrained(tmp_path / "fold", dtype=torch.float32).eval()
    for (name, a), (_, b) in zip(in_memory.state_dict().items(), loaded.state_dict().items(), strict=True):
        assert torch.equal(a, b), name
    with pytest.raises(SystemExit, match="folds nothing"):
        gap.main(["fold", "--drafter", str(source), "--offset", "0", "--out", str(tmp_path / "x")])


@pytest.fixture(scope="module")
def plan(tiny, tmp_path_factory):  # noqa: F811
    """Everything the count command reads, for the tiny models: the file's ranges with its cache inputs, a1 and a2
    as read out of a copy (a2 standing in for the LiteRT drafter too), their own ranges, and their folds."""
    root = tmp_path_factory.mktemp("e1-gap")
    (root / "ranges.json").write_text(json.dumps(_ranges_with_cache()))
    own = _ranges(0.05, 1)
    (root / "own.json").write_text(json.dumps(own))
    dirs = {}
    for name, source in (("litert", "a2"), ("a1", "a1"), ("a2", "a2")):
        path = root / name
        path.mkdir()
        for item in (tiny / source).iterdir():
            (path / item.name).write_bytes(item.read_bytes())
        (path / "extracted.json").write_text("{}")
        dirs[name] = path
    for name in ("a1", "a2"):
        gap.write_folded(dirs[name], root / f"{name}-fold")
        dirs[f"{name}-fold"] = root / f"{name}-fold"
    return root, dirs


def test_the_count_is_choice_hits_under_each_convention(tiny, table, plan):  # noqa: F811
    from chat_vpa.e1_common import load_target
    from chat_vpa.e1_count import continuations
    from chat_vpa.e1_train import choice_hits, cluster_map, prepare, tokens_per_cycle

    root, dirs = plan
    out = root / "count"
    assert gap.main(["count", "--model", str(tiny / "model"), "--table", str(table), "--prompts",
                     str(tiny / "prompts.jsonl"), "--ranges", str(root / "ranges.json"),
                     *[x for name in ("litert", "a1", "a2", "a1-fold", "a2-fold") for x in (f"--{name}",
                                                                                         str(dirs[name]))],
                     *[x for name in ("a1-own", "a2-own", "a1-fold-own", "a2-fold-own")
                       for x in (f"--{name}", str(root / "own.json"))],
                     "--batch-size", "2", "--device", "cpu", "--out", str(out)]) == 0
    result = json.loads((out / "count.json").read_text())
    assert list(result["drafters"]) == [label for label, *_ in gap.PLAN] and not result["skipped"]
    assert result["kv_scales"] == SCALES
    target, tokenizer = load_target(tiny / "model", "fp32", torch.device("cpu"))
    records, _ = continuations(table, tiny / "prompts.jsonl", tokenizer)
    examples, _ = prepare(records)
    for label, ranges, name in (("a1-held@lt", None, "lt"), ("a2-held+own@lt+kv", "own", "lt+kv"),
                                ("a1-fold@lt", None, "lt"), ("litert+file", "file", "transformers")):
        key = {"a1-held@lt": "a1", "a2-held+own@lt+kv": "a2", "a1-fold@lt": "a1-fold", "litert+file": "litert"}[label]
        drafter = transformers.Gemma4AssistantForCausalLM.from_pretrained(dirs[key], dtype=torch.float32).eval()
        rule = gap.convention(name, SCALES if name == "lt+kv" else None)
        handle = rule.install(drafter)
        modules = None if ranges is None else json.loads((root / f"{'ranges' if ranges == 'file' else ranges}.json")
                                                         .read_text())["modules"]
        with torch.no_grad():
            if modules is None:
                _, whole, _ = choice_hits(target, drafter, None, 4, examples, 2, tokenizer.pad_token_id or 0,
                                          torch.device("cpu"), 1_024, cluster_map(drafter))
            else:
                with static_activations(drafter, modules):
                    _, whole, _ = choice_hits(target, drafter, None, 4, examples, 2, tokenizer.pad_token_id or 0,
                                              torch.device("cpu"), 1_024, cluster_map(drafter))
        handle.remove()
        counted = result["drafters"][label]
        assert counted["whole_vocabulary"]["per_prompt"]["3"] == [list(tokens_per_cycle(h, 3)) for h in whole], label
        assert not counted["clustered_is_its_own"] and counted["plan"]["convention"] == name
        assert counted["convention"]["name"] == name and (counted["convention"]["kv"] is not None) == (name == "lt+kv")
    pairs = {(x["later"], x["earlier"]) for x in result["comparisons_whole_vocabulary"]}
    assert pairs == set(gap.PAIRS)
    report = (out / "count.md").read_text()
    assert "| a1-held@lt |" in report and "| a2-held+own@lt+kv | full_attention k |" in report
    # Without the folds, their entries are not counted and say so.
    out2 = root / "count-partial"
    assert gap.main(["count", "--model", str(tiny / "model"), "--table", str(table), "--prompts",
                     str(tiny / "prompts.jsonl"), "--ranges", str(root / "ranges.json"), "--a1", str(dirs["a1"]),
                     "--lengths", "3", "--batch-size", "2", "--device", "cpu", "--out", str(out2)]) == 0
    partial = json.loads((out2 / "count.json").read_text())
    assert list(partial["drafters"]) == ["a1-held", "a1-held@lt"]
    assert "a1-fold@lt" in partial["skipped"] and "not counted" in (out2 / "count.md").read_text()


def test_the_calibration_at_a_convention_is_e1_static_under_its_hook(tiny, plan, tmp_path):  # noqa: F811
    from chat_vpa.e1_common import load_target
    from chat_vpa.e1_rollouts import read_rollouts
    from chat_vpa.e1_static import calibrate
    from chat_vpa.e1_train import prepare

    root, dirs = plan
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny / "model")
    rollouts = _rollouts(tmp_path / "rollouts", tokenizer)
    out = tmp_path / "cal"
    assert gap.main(["calibrate", "--model", str(tiny / "model"), "--ranges", str(root / "ranges.json"),
                     "--rollouts", str(rollouts), "--limit", "2", "--depths", "3", "--drafter",
                     f"a1-fold={dirs['a1-fold']}", "--device", "cpu", "--out", str(out)]) == 0
    got = json.loads((out / "a1-fold" / "ranges.json").read_text())
    assert got["convention"]["name"] == "lt+kv" and got["convention"]["kv"]
    target, _ = load_target(tiny / "model", "fp32", torch.device("cpu"))
    drafter = transformers.Gemma4AssistantForCausalLM.from_pretrained(dirs["a1-fold"], dtype=torch.float32).eval()
    handle = gap.convention("lt+kv", SCALES).install(drafter)
    examples, _ = prepare(read_rollouts(rollouts, 2))
    want = calibrate(target, drafter, _ranges_with_cache()["modules"], examples, 3, tokenizer.pad_token_id or 0,
                     torch.device("cpu"))
    handle.remove()
    assert got["modules"] == json.loads(json.dumps(want["modules"]))
    plain = calibrate(target, drafter, _ranges_with_cache()["modules"], examples, 3, tokenizer.pad_token_id or 0,
                      torch.device("cpu"))
    assert plain["modules"] != want["modules"]                         # the convention reaches the attention's output


def test_the_engines_log_by_hand():
    text = "\n".join([
        "I0000 noise before any engine",
        "I0000 ... llm_litert_mtp_drafter.cc:174] MTP Drafter - Success rate: 0.5",        # stray: no engine open
        "@@ e1-gap engine 0 begin",
        "I0000 00:00:1.0 801 executor.cc:1] loading",
        "I0000 00:00:2.0 801 llm_litert_mtp_drafter.cc:174] MTP Drafter - Success rate: 0.353333",
        "@@ e1-gap engine 0 end",
        "@@ e1-gap engine 1 begin",
        "@@ e1-gap engine 1 end",
        "@@ e1-gap engine 2 begin",
        "x MTP Drafter - Success rate: 0",
        "x MTP Drafter - Success rate: 1",                                                  # the last one counts
        "@@ e1-gap engine 2 end"])
    rates, stray = gap.parse_engine_log(text)
    assert rates == {0: 0.353333, 1: None, 2: 1.0} and stray == 1


def test_rounds_and_accepted_drafts_from_a_rate_and_the_decoded_tokens():
    # Two responses: 14 rounds with 12 accepted drafts and 16 with 20 (rate 32 / 90, as the log prints it), each
    # response's first token beside its rounds.
    rate = float(f"{32 / 90:.6g}")
    got = gap.rounds_and_accepted(rate, [1 + 12 + 14, 1 + 20 + 16])
    assert (got["rounds"], got["accepted"]) == (30, 32) and got["residual"] < 1e-3
    assert gap.rounds_and_accepted(0.0, [20]) == {"rounds": 19, "accepted": 0, "residual": 0.0,
                                                  "unrounded": [19.0, 0.0]}
    assert gap.rounds_and_accepted(None, [1, 1])["rounds"] == 0
    assert got["unrounded"] == [pytest.approx(30, abs=1e-3), pytest.approx(32, abs=1e-3)]
    with pytest.raises(ValueError, match="no success rate"):
        gap.rounds_and_accepted(None, [5])
    with pytest.raises(ValueError, match="not a share"):
        gap.rounds_and_accepted(1.5, [5])
    engines = [{"engine": 0, "ids": ["p0"], "rounds": 30, "accepted": 32, "residual": 0.001},
               {"engine": 1, "ids": ["p1"], "rounds": 10, "accepted": 0, "residual": 0.0}]
    records = [{"id": "p0", "same_text_as_reference": True}, {"id": "p1", "same_text_as_reference": False}]
    s = gap.engine_summary(engines, records)
    assert (s["rounds"], s["drafted"], s["accepted"]) == (40, 120, 32)
    assert s["rate"] == pytest.approx(32 / 120) and s["accepted_per_round"] == pytest.approx(0.8)
    assert s["tokens_per_round"] == pytest.approx(1.8) and s["same_text_as_reference"] == 1 and s["compared"] == 2


def _conversation(rng, max_new, hit, stop_after):
    """One conversation of LiteRT-LM 0.20.0's speculative loop, written from its sources (executor and tasks.cc):
    a priming step emits one token, then every round emits its accepted drafts (0 to 3) and one token more; a stop
    token after ``stop_after`` tokens, or the budget, ends the turn, and what the last call emitted beyond it is
    rolled back. The drafter's counters keep every round whole. Returns (decoded tokens T, rounds, accepted drafts,
    rolled back)."""
    emitted = rounds = accepted = 0
    first = True
    while True:
        a = sum(rng.random() < hit for _ in range(3)) if hit < 1 else 3
        a = min(a, next(k for k in range(4) if k == 3 or rng.random() > hit))      # accepted drafts: a prefix
        call = (1 if first else 0) + a + 1                                         # what this Decode call emits
        rounds, accepted, first = rounds + 1, accepted + a, False
        end = min(stop_after, max_new)
        if emitted + call >= end:
            return end, rounds, accepted, emitted + call - end
        emitted += call


def test_the_rollback_accounting_against_the_runtimes_loop():
    rng = random.Random(7)
    identified, rolled = 0, 0
    for case in range(3000):
        hit = rng.choice([0.0, 0.03, 0.1, 0.36, 0.6, 0.9])
        max_new = rng.choice([1, 2, 5, 40, 256])
        stop_after = rng.randint(1, 300)
        t, rounds, accepted, d = _conversation(rng, max_new, hit, stop_after)
        assert 0 <= d <= (4 if t == 1 else 3) and t == 1 + rounds + accepted - d   # the identity, by construction
        logged = f"{accepted / (3 * rounds):.6g}"
        got = gap.rolled_back(logged, [t])
        assert got["identified"] and got["residual"] < 1e-3, case                  # the truth always fits
        if got["solutions"] == 1:
            identified += 1
            assert (got["rounds"], got["accepted"], got["rolled_back"]) == (rounds, accepted, d), case
        else:                          # a rate of 1/6, 1/3 or 2/3: the same drafts per round, the fewest rolled back
            assert logged in ("0.166667", "0.333333", "0.666667"), case
            assert got["accepted"] * rounds == accepted * got["rounds"] and got["rolled_back"] <= d, case
            alternative = got["alternative"]
            assert alternative["rolled_back"] >= d and alternative["accepted"] * rounds == accepted * alternative["rounds"]
        rolled += d > 0
        if d == 0:                                                                 # the registered accounting
            plain = gap.rounds_and_accepted(float(logged), [t])
            assert (plain["rounds"], plain["accepted"]) == (rounds, accepted) and plain["residual"] < 1e-3
    assert identified >= 0.96 * 3000 and rolled > 300
    # A rate of 1/3 holds (R, A, D) and (R + 1, A + 1, D + 2) alike: the fewest rolled back, the other beside it.
    two = gap.rolled_back("0.333333", [1 + 10 + 10])
    assert (two["rounds"], two["accepted"], two["rolled_back"], two["solutions"]) == (10, 10, 0, 2)
    assert two["alternative"] == {"rounds": 11, "accepted": 11, "rolled_back": 2}
    # A rate that no (R, A, D) reproduces: not identified, and the residual says so.
    none = gap.rolled_back("0.123457", [30])
    assert not none["identified"] and none["solutions"] == 0 and none["residual"] == 1.0
    # Google's rate of 11.18 with one token rolled back: the registered accounting misses by 1 / (1 + 3 r).
    t = 1 + 100 + 107 - 1
    plain = gap.rounds_and_accepted(float(f"{107 / 300:.6g}"), [t])
    assert plain["residual"] == pytest.approx(1 / (1 + 107 / 100), abs=1e-3)
    assert gap.rolled_back(f"{107 / 300:.6g}", [t])["rolled_back"] == 1
    # Two conversations in one engine, and an engine that never drafted.
    both = gap.rolled_back(f"{(20 + 4) / (3 * (15 + 8)):.6g}", [1 + 15 + 20 - 2, 1 + 8 + 4 - 1])
    assert (both["rounds"], both["accepted"], both["rolled_back"]) == (23, 24, 3) and both["identified"]
    assert gap.rolled_back(None, [1, 1]) == {"rounds": 0, "accepted": 0, "rolled_back": 0, "residual": 0.0,
                                             "identified": True, "solutions": 1}
    with pytest.raises(ValueError, match="not a share"):
        gap.rolled_back("1.5", [5])


def _engine_run(path, conversations, tag_rates=None):
    """An engine run's directory as ``engine`` writes it: per conversation (T, rounds, accepted), one engine each,
    the summary by the registered accounting, the samples, and the log with each engine's rate as printed."""
    path.mkdir(parents=True)
    lines, engines, records = [], [], []
    for i, (t, rounds, accepted) in enumerate(conversations):
        printed = f"{accepted / (3 * rounds):.6g}"
        lines += [f"@@ e1-gap engine {i} begin", f"I0000 x.cc:174] MTP Drafter - Success rate: {printed}",
                  f"@@ e1-gap engine {i} end"]
        engines.append({"engine": i, "ids": [f"p{i}"], "rate": float(printed), "decode_tokens": [t],
                        **gap.rounds_and_accepted(float(printed), [t])})
        records.append({"id": f"p{i}", "engine": i, "decode_tokens": t, "same_text_as_reference": True})
    (path / "native.log").write_text("\n".join(lines) + "\n")
    (path / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = gap.engine_summary(engines, records)
    summary.update({"model": {"file": f"{path.name}.litertlm"}, "environment": {"runtime": "LiteRT-LM 0.20.0",
                    "backend": "cpu", "cpu_threads": 4}, "per_engine": 1, "max_new_tokens": 256})
    (path / "summary.json").write_text(json.dumps(summary))
    return path


def test_the_recount_command_reads_w1_and_w2c_where_the_registered_accounting_did_not(tmp_path):
    rng = random.Random(3)
    truth, runs = {}, {}
    for tag, hit in (("google", 0.36), ("control", 0.0), ("a1-cal", 0.04), ("a2-cal", 0.04)):
        conversations = []
        for _ in range(30):
            t, rounds, accepted, _ = _conversation(rng, 256, hit, rng.randint(150, 300))
            conversations.append((t, rounds, accepted))
        truth[tag] = (sum(c[1] for c in conversations), sum(c[2] for c in conversations))
        runs[tag] = _engine_run(tmp_path / "engine" / tag, conversations)
    count = _count_result({"litert+file@lt+kv": 1.73, "a1-held+own@lt+kv": 1.46, "a2-held+own@lt+kv": 1.46})
    _pair(count, "litert+file@lt+kv", "litert+file@lt", (0.9, 0.89, 0.92))
    (tmp_path / "count").mkdir()
    (tmp_path / "count" / "count.json").write_text(json.dumps(count))
    speed = {"tokens_per_round": {"google": {"point": 2.06}, "a1-cal": {"point": 1.12}, "a2-cal": {"point": 1.12}}}
    (tmp_path / "speed.json").write_text(json.dumps(speed))
    registered = [json.loads((runs[tag] / "summary.json").read_text())["largest_residual"] for tag in runs]
    assert max(registered) > gap.RESIDUAL_LIMIT                                    # the registered check fails
    engines = []
    for tag, run in runs.items():
        out = tmp_path / "again" / tag
        assert gap.main(["recount", "--run", str(run), "--out", str(out)]) == 0
        again = json.loads((out / "summary.json").read_text())
        assert (again["rounds"], again["accepted"]) == truth[tag]
        assert again["accounting"]["identified"] == 30 and again["largest_residual"] < 1e-3
        assert again["accounting"]["alternative_accepted_per_round"] == pytest.approx(
            again["accepted_per_round"], abs=0.02)
        assert "engines identified" in (out / "engine.md").read_text()
        engines += ["--engine", f"{tag}={out}"]
    assert gap.main(["read", "--count", str(tmp_path / "count"), "--speed", str(tmp_path / "speed.json"),
                     *engines, "--out", str(tmp_path / "read")]) == 0
    decision = json.loads((tmp_path / "read" / "decision.json").read_text())
    assert decision["accounting"]["fits"] and decision["w1"]["files"]["control"]["agrees"]
    assert {x["engine"] for x in decision["w2c"]["rows"]} == {"google", "a1-cal", "a2-cal"}
    # A log whose rate is not the summary's is refused.
    broken = tmp_path / "engine" / "google" / "native.log"
    broken.write_text(broken.read_text().replace("Success rate: ", "Success rate: 0.9", 1))
    with pytest.raises(SystemExit, match="cannot be counted again"):
        gap.main(["recount", "--run", str(runs["google"]), "--out", str(tmp_path / "broken")])


def _run(per_prompt, same=True):
    """An engine run's summary with one engine per prompt: (accepted, rounds) per prompt."""
    engines = [{"engine": i, "ids": [f"p{i}"], "accepted": a, "rounds": r, "residual": 0.0}
               for i, (a, r) in enumerate(per_prompt)]
    records = [{"id": f"p{i}", "same_text_as_reference": same} for i in range(len(per_prompt))]
    return gap.engine_summary(engines, records)


def _count_result(points):
    """A count result with the whole-vocabulary tokens per cycle at G = 3 of each label, and the comparisons
    (difference and kept, as e1_count.compare reports them) of the pairs given."""
    drafters = {label: {"whole_vocabulary": {"tokens_per_cycle": {"3": value}}} for label, value in points.items()}
    return {"drafters": drafters, "comparisons_whole_vocabulary": []}


def _pair(result, later, earlier, kept, difference=(0.0, -0.01, 0.01)):
    result["comparisons_whole_vocabulary"].append({
        "later": later, "earlier": earlier, "g": 3,
        "difference": dict(zip(("point", "low", "high"), difference, strict=True)),
        "kept": None if kept is None else dict(zip(("point", "low", "high"), kept, strict=True))})


def test_the_rules_w1_to_w4_by_hand():
    count = _count_result({"litert+file@lt+kv": 1.95, "a1-held+own@lt+kv": 1.14, "a2-held+own@lt+kv": 1.13,
                           "a1-fold+own@lt+kv": 1.45, "a2-fold+own@lt+kv": 1.50, "litert+file": 1.78,
                           "a1-held+own": 1.50, "a2-held+own": 1.53})
    _pair(count, "a1-held@lt", "a1-held", (0.25, 0.20, 0.31))                  # at least half
    _pair(count, "a1-held+own@lt", "a1-held+own", (0.30, 0.25, 0.36))
    _pair(count, "a2-held@lt", "a2-held", (0.60, 0.52, 0.68))                  # part
    _pair(count, "a2-held+own@lt", "a2-held+own", (0.95, 0.91, 0.99))          # nothing that matters
    _pair(count, "litert@lt", "litert", (1.40, 1.30, 1.50), (0.2, 0.15, 0.25))
    _pair(count, "litert+file@lt", "litert+file", (1.10, 0.95, 1.20), (0.05, -0.02, 0.1))
    _pair(count, "a1-fold@lt", "a1-held", (0.97, 0.92, 1.01))                  # the fold restores A1
    _pair(count, "a2-fold@lt", "a2-held", (0.88, 0.80, 0.95))                  # not A2
    _pair(count, "litert+file@lt+kv", "litert+file@lt", (0.9, 0.8, 1.0))       # the simulated cache's control holds
    r = gap.read(count, {}, None)
    assert r["w2"]["a1-held"]["float"]["reading"] == "at least half"
    assert r["w2"]["a1-held"]["static"]["reading"] == "at least half"
    assert r["w2"]["a2-held"]["float"]["reading"] == "part" and r["w2"]["a2-held"]["static"]["reading"] == "nothing"
    assert r["w2"]["litert"]["float"]["reading"] == "it accepts more at LiteRT-LM's position"
    assert r["w2"]["litert"]["static"]["reading"] == "undecided"
    assert r["w3"]["a1"]["holds"] and not r["w3"]["a2"]["holds"]
    assert r["make_copies"] == {"a1": True, "a2": False}
    assert r["w1"] is None and r["w2c"] is None and r["w4"] == {}
    # The engine runs: 50 prompts each; accepted drafts per round 1.06 (Google), 0.12 (the calibrated copies).
    def per(accepted, rounds, n=50):
        return [(accepted, rounds)] * n
    engines = {"google": _run(per(53, 50)), "control": _run(per(0, 80)), "a1-cal": _run(per(6, 50)),
               "a2-cal": _run(per(6, 50)), "a1-fold": _run(per(24, 50)), "a2-fold": _run(per(9, 50), same=False)}
    speed = {"tokens_per_round": {"google": {"point": 2.06}, "a1-cal": {"point": 1.12}, "a2-cal": {"point": 1.25}}}
    r = gap.read(count, engines, speed)
    w1 = r["w1"]["files"]
    assert w1["google"]["agrees"] and w1["a1-cal"]["agrees"] and w1["control"]["agrees"]
    assert not w1["a2-cal"]["agrees"] and not r["w1"]["holds"]                # 0.12 against 0.25 by speed
    rows = {x["engine"]: x for x in r["w2c"]["rows"]}
    assert rows["google"]["ratio"] == pytest.approx(1.06 / 0.95) and rows["google"]["inside"]
    assert rows["a1-cal"]["ratio"] == pytest.approx(0.12 / 0.14) and rows["a1-cal"]["inside"]
    assert rows["a2-cal"]["ratio"] == pytest.approx(0.12 / 0.13) and r["w2c"]["reproduced"]
    assert not rows["a1-fold"]["registered"] and rows["a1-fold"]["ratio"] == pytest.approx(0.48 / 0.45)
    before = {x["engine"]: x for x in r["w2c"]["transformers_convention"]}
    assert before["a1-cal"]["ratio"] == pytest.approx(0.12 / 0.50)
    assert r["w4"]["a1"]["ratio"]["point"] == pytest.approx(4.0) and "most of the gap" in r["w4"]["a1"]["reading"]
    assert r["w4"]["a1"]["exact"] and not r["w4"]["a2"]["exact"]
    assert r["w4"]["a2"]["ratio"]["point"] == pytest.approx(1.5) and "part of the gap" in r["w4"]["a2"]["reading"]
    assert r["w4"]["e3"]["reading"] == "a2-fold accepts fewer than a1-fold clearly"
    assert r["shares_of_google"]["a1-cal"]["point"] == pytest.approx(0.12 / 1.06)
    assert r["w2c"]["cache_control"]["holds"]
    # Where Google's drafter does not survive the simulated cache, the simulations without it are read.
    failing = json.loads(json.dumps(count))
    failing["comparisons_whole_vocabulary"][-1]["kept"] = {"point": 0.3, "low": 0.2, "high": 0.4}
    failing["drafters"].update({"litert+file@lt": {"whole_vocabulary": {"tokens_per_cycle": {"3": 2.0}}},
                                "a1-held+own@lt": {"whole_vocabulary": {"tokens_per_cycle": {"3": 1.1}}},
                                "a2-held+own@lt": {"whole_vocabulary": {"tokens_per_cycle": {"3": 1.1}}}})
    without = gap.read(failing, engines, speed)["w2c"]
    assert not without["cache_control"]["holds"]
    assert [x["simulation"] for x in without["rows"]] == ["litert+file@lt", "a1-held+own@lt", "a2-held+own@lt"]
    engines["a1-cal"] = _run(per(12, 50))
    r = gap.read(count, engines, speed)
    assert not {x["engine"]: x for x in r["w2c"]["rows"]}["a1-cal"]["inside"] and not r["w2c"]["reproduced"]
    assert "the interval holds 1" in gap.read(count, {**engines, "a1-fold": _run(per(12, 50))}, None)["w4"]["a1"]["reading"]
    text = gap.render_read(r)
    for needle in ("W1:", "W2a, a1-held (float)", "W2b, the LiteRT drafter", "W2c:", "W3", "W4", "E3, a2-fold"):
        assert needle in text, needle
    # Rounds that do not come out as integers: the accounting is wrong, and nothing of the engine is read.
    engines["google"]["largest_residual"] = 0.4
    r = gap.read(count, engines, speed)
    assert not r["accounting"]["fits"] and "not read" in r["w1"]["reading"] and r["w4"] == {}
    assert r["make_copies"] == {"a1": True, "a2": False}                       # the count's rules still stand


def test_the_read_command_writes_the_decision(tmp_path):
    count = _count_result({})
    _pair(count, "a1-held@lt", "a1-held", (0.25, 0.20, 0.31))
    _pair(count, "a1-fold@lt", "a1-held", (0.97, 0.92, 1.01))
    (tmp_path / "count").mkdir()
    (tmp_path / "count" / "count.json").write_text(json.dumps(count))
    run = tmp_path / "google"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps(_run([(2, 2), (1, 1)])))
    assert gap.main(["read", "--count", str(tmp_path / "count"), "--engine", f"google={run}", "--out",
                     str(tmp_path / "read")]) == 0
    decision = json.loads((tmp_path / "read" / "decision.json").read_text())
    assert decision["make_copies"] == {"a1": True, "a2": False} and decision["w1"] is None
    assert "W1: not read" in (tmp_path / "read" / "reading.md").read_text()


@pytest.mark.skipif(not os.environ.get("CHAT_VPA_LITERT"), reason="set CHAT_VPA_LITERT=PYTHON:MODEL to run LiteRT-LM")
def test_the_engine_command_end_to_end(tmp_path):
    python, model = os.environ["CHAT_VPA_LITERT"].split(":", 1)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"id": f"p{i}", "prompt": text}) + "\n"
                               for i, text in enumerate(["Hello there", "Name a colour."])))
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PYTHONPATH"] = str(ROOT)
    out = tmp_path / "run"
    command = [python, "-m", "chat_vpa.e1_gap", "engine", "--model", model, "--prompts", str(prompts),
               "--limit", "2", "--max-new-tokens", "12", "--threads", "2", "--cache-dir", str(tmp_path / "cache"),
               "--out", str(out)]
    subprocess.run(command, check=True, env=env, cwd=tmp_path, capture_output=True, timeout=600)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["prompts"] == 2 and len(summary["engines"]) == 2
    assert all(e["rate"] is not None for e in summary["engines"])          # each engine logged its counters
    samples = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
    for e, s in zip(summary["engines"], samples, strict=True):
        assert e["rounds"] + e["accepted"] == s["decode_tokens"] - 1 and e["residual"] < 0.01
    # The same file again, its first run's texts as the reference: deterministic, so exact.
    reference = tmp_path / "reference.jsonl"
    reference.write_text("".join(json.dumps({**s, "mode": "off"}) + "\n" for s in samples))
    subprocess.run([*command[:-2], "--reference", str(reference), "--out", str(tmp_path / "again")], check=True,
                   env=env, cwd=tmp_path, capture_output=True, timeout=600)
    again = json.loads((tmp_path / "again" / "summary.json").read_text())
    assert again["same_text_as_reference"] == 2 and again["compared"] == 2
    assert "Success rate" in (out / "native.log").read_text()
