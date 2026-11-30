# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""The drafter's 8-bit activations as the LiteRT graph holds them (``chat_vpa.e1_static``, docs/e1.md Section 11.17):
the quantisation against a loop over the integers; what every module is handed inside ``static_activations``,
recorded before and after the simulation's hooks, against ``fake_quantise`` of what it would have been handed (the
output projection against the final norm's own output, the token table against ``qd8``); the clipped counts by
hand; the calibration's ranges against the extremes recorded by hooks of the test's own over the same run; the
rules V1 and V2 by hand; and ``e1_count --static`` against ``choice_hits`` inside the context."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4AssistantForCausalLM"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4 drafter", allow_module_level=True)

from test_e1_count import table  # noqa: E402,F401  (a decode table of the tiny target)
from test_e1_measure import tiny  # noqa: E402,F401  (the tiny target, drafters a1 and a2, prompts)

from chat_vpa import e1_count as ec  # noqa: E402
from chat_vpa import e1_static as es  # noqa: E402
from chat_vpa.e1_common import chat_ids  # noqa: E402
from chat_vpa.e1_p3_route import calibrated, representable  # noqa: E402

LAYERS = 4


def _names():
    names = ["pre_projection", "post_projection"]
    for layer in range(LAYERS):
        names += [f"model.layers.{layer}.self_attn.q_proj", f"model.layers.{layer}.self_attn.o_proj",
                  f"model.layers.{layer}.mlp.gate_proj", f"model.layers.{layer}.mlp.up_proj",
                  f"model.layers.{layer}.mlp.down_proj"]
    return names


def _side(scale, zero):
    low, high = representable(scale, zero)
    return {"scale": scale, "zero_point": zero, "low": low, "high": high}


def _ranges(scale=0.02, zero=3):
    """Every quantised matrix of the tiny drafter static on both sides (narrow, so that some values clip), the
    token table's input dynamic, as the LiteRT graph holds them."""
    modules = {name: {"input": _side(scale, zero), "output": _side(1.5 * scale, -zero)} for name in _names()}
    modules["lm_head"] = {"input": {"dynamic": True}, "output": None}
    return {"version": 1, "modules": modules}


def _call(tiny):  # noqa: F811
    target = transformers.Gemma4ForConditionalGeneration.from_pretrained(tiny / "model", dtype=torch.float32).eval()
    drafter = transformers.Gemma4AssistantForCausalLM.from_pretrained(tiny / "a1", dtype=torch.float32).eval()
    ids = [2] + torch.randint(6, 200, (14,), generator=torch.Generator().manual_seed(4)).tolist()
    q = 9
    with torch.no_grad():
        out = target(input_ids=torch.tensor([ids[:q]]), output_hidden_states=True, return_shared_kv_states=True,
                     use_cache=False)
    kv = {name: (v[0][:, :, :q + 1], v[1][:, :, :q + 1]) for name, v in out.shared_kv_states.items()}
    inputs = torch.cat([target.get_input_embeddings()(torch.tensor([[ids[q]]])), out.hidden_states[-1][:, -1:]],
                       -1).detach()

    def call():
        with torch.no_grad():
            return drafter(inputs_embeds=inputs, attention_mask=torch.ones(1, q + 1, dtype=torch.long),
                           position_ids=torch.tensor([[q]]), shared_kv_states=kv, use_cache=False)

    return drafter, call


def test_fake_quantise_is_the_integers_of_the_range():
    scale, zero = 0.25, -3
    values = torch.tensor([0.0, 0.1, 0.125, -0.125, 0.375, 1.0, -40.0, 40.0, 31.0, 32.5, -31.25])
    by_hand = []
    for v in values.tolist():
        q = min(max(int(np.rint(v / scale)) + zero, -128), 127)         # ties to even, as torch.round
        by_hand.append((q - zero) * scale)
    assert es.fake_quantise(values, scale, zero).tolist() == pytest.approx(by_hand)
    # The ends by hand: -128 - (-3) = -125 steps, 127 + 3 = 130 steps.
    assert es.fake_quantise(torch.tensor([-40.0, 40.0]), scale, zero).tolist() == [-31.25, 32.5]
    held = es.fake_quantise(values.double(), scale, zero)
    assert held.dtype == torch.float64
    assert torch.equal(es.fake_quantise(held, scale, zero), held)        # a fixed point: already on the grid


def test_inside_the_context_every_module_is_handed_what_the_graph_would_hand_it(tiny):  # noqa: F811
    from chat_vpa.e1_count import qd8

    drafter, call = _call(tiny)
    ranges = _ranges()
    plain = call()
    before, after = {}, {}

    def record(into, inputs=True, outputs=True):
        hooks = []
        for name in _names():
            module = drafter.get_submodule(name)
            if inputs:
                hooks.append(module.register_forward_pre_hook(
                    lambda _m, args, name=name: into.__setitem__((name, "input"), args[0].clone())))
            if outputs:
                hooks.append(module.register_forward_hook(
                    lambda _m, _args, output, name=name: into.__setitem__((name, "output"), output.clone())))
        hooks.append(drafter.model.norm.register_forward_hook(
            lambda _m, _args, output: into.__setitem__(("norm", "output"), output.clone())))
        return hooks

    # Pre-hooks run in the order they were registered, so the first set sees what a module is handed before the
    # simulation; a module's forward hooks likewise, so the first set sees the module's own output.
    first = record(before)
    with es.static_activations(drafter, ranges["modules"]) as totals:
        second = record(after)
        held = call()
    for hook in first + second:
        hook.remove()
    for (name, side), value in after.items():
        if name == "norm":
            continue
        raw = before[("norm", "output")] if name == "post_projection" and side == "input" else before[(name, side)]
        r = ranges["modules"][name][side]
        assert torch.equal(value, es.fake_quantise(raw, r["scale"], r["zero_point"])), (name, side)
    # What leaves the norm (the token table's input) is qd8 of its own output; the output projection was handed that
    # copy and computes from the norm's own output, quantised; its own output is what the call returns.
    assert torch.equal(after[("norm", "output")], qd8(before[("norm", "output")]))
    assert torch.equal(before[("post_projection", "input")], after[("norm", "output")])
    assert not torch.equal(before[("post_projection", "input")], before[("norm", "output")])
    assert torch.equal(held.last_hidden_state, after[("post_projection", "output")])
    # The clipped values and the error, by hand from the recorded tensors.
    for (name, side), t in totals.items():
        raw = before[("norm", "output")] if name == "post_projection" and side == "input" else before[(name, side)]
        r = ranges["modules"][name][side]
        low, high = representable(r["scale"], r["zero_point"])
        assert t["n"] == raw.numel() and t["clipped"] == float(((raw < low) | (raw > high)).sum()), (name, side)
        assert t["sse"] == pytest.approx(float((after[(name, side)] - raw).pow(2).sum()), rel=1e-5)
    assert len(totals) == 2 * len(_names())
    assert sum(t["clipped"] for t in totals.values()) > 0                # the narrow ranges clip somewhere
    assert not torch.equal(held.logits, plain.logits)
    assert torch.equal(call().logits, plain.logits)                      # the hooks are gone with the context
    # A side that is not static is left alone: only the down projections' inputs simulated.
    only = {name: {"input": None, "output": None} for name in _names()}
    for layer in range(LAYERS):
        only[f"model.layers.{layer}.mlp.down_proj"]["input"] = _side(0.02, 3)
    with es.static_activations(drafter, only) as totals:
        call()
    assert {key for key in totals} == {(f"model.layers.{k}.mlp.down_proj", "input") for k in range(LAYERS)}
    with pytest.raises(AttributeError):
        with es.static_activations(drafter, {"model.layers.9.mlp.down_proj": {"input": _side(0.1, 0)}}):
            pass
    with pytest.raises(ValueError, match="token table's output is static"):
        with es.static_activations(drafter, {"lm_head": {"input": {"dynamic": True}, "output": _side(0.1, 0)}}):
            pass


def _rollouts(path, tokenizer, count=3, length=12):
    """Training rollouts in e1_rollouts' layout, written by hand: one chunk and its metadata."""
    path.mkdir(parents=True)
    generator = torch.Generator().manual_seed(8)
    with open(path / "chunk-000000.jsonl", "w", encoding="utf-8") as handle:
        for i in range(count):
            response = torch.randint(6, 200, (length,), generator=generator).tolist()
            handle.write(json.dumps({"id": f"r{i}", "number": i, "prompt_ids": chat_ids(tokenizer, f"Tell me {i}."),
                                     "response_ids": response, "stop_id": None, "text": ""}) + "\n")
    (path / "chunk-000000.json").write_text("{}")
    return path


def test_the_calibration_is_the_extremes_of_the_drafters_own_values(tiny, tmp_path):  # noqa: F811
    from chat_vpa.e1_rollouts import read_rollouts
    from chat_vpa.e1_train import choice_hits, cluster_map, prepare

    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny / "model")
    rollouts = _rollouts(tmp_path / "rollouts", tokenizer)
    ranges = _ranges(0.01, 0)
    path = tmp_path / "ranges.json"
    path.write_text(json.dumps(ranges))
    out = tmp_path / "static"
    assert es.main(["calibrate", "--model", str(tiny / "model"), "--ranges", str(path), "--rollouts",
                    str(rollouts), "--limit", "2", "--depths", "3", "--drafter", f"a1={tiny / 'a1'}", "--device",
                    "cpu", "--out", str(out)]) == 0
    own = json.loads((out / "a1" / "ranges.json").read_text())
    assert own["examples"] == 2 and set(own["modules"]) == set(ranges["modules"])
    assert own["modules"]["lm_head"] == ranges["modules"]["lm_head"]
    # The extremes by hooks of this test's own over the same run.
    target = transformers.Gemma4ForConditionalGeneration.from_pretrained(tiny / "model", dtype=torch.float32).eval()
    drafter = transformers.Gemma4AssistantForCausalLM.from_pretrained(tiny / "a1", dtype=torch.float32).eval()
    extremes, hooks = {}, []

    def keep(key, value):
        low, high = extremes.get(key, (math.inf, -math.inf))
        extremes[key] = (min(low, float(value.min())), max(high, float(value.max())))

    for name in _names():
        module = drafter.get_submodule(name)
        hooks.append(module.register_forward_pre_hook(lambda _m, args, name=name: keep((name, "input"), args[0])))
        hooks.append(module.register_forward_hook(lambda _m, _a, output, name=name: keep((name, "output"), output)))
    examples, _ = prepare(read_rollouts(rollouts, 2))
    with torch.no_grad():
        choice_hits(target, drafter, None, 3, examples, 1, tokenizer.pad_token_id or 0, torch.device("cpu"), 1_024,
                    cluster_map(drafter))
    for hook in hooks:
        hook.remove()
    for name in _names():
        for side in ("input", "output"):
            low, high = extremes[(name, side)]
            if name == "pre_projection" and side == "input":
                file_ = ranges["modules"][name][side]
                low, high = min(low, file_["low"]), max(high, file_["high"])
            scale, zero = calibrated(low, high)
            got = own["modules"][name][side]
            assert (got["scale"], got["zero_point"]) == (pytest.approx(scale, rel=1e-6), zero), (name, side)
            assert got["low"] <= min(low, 0) + got["scale"] and got["high"] >= max(high, 0) - got["scale"]
    report = json.loads((out / "calibration.json").read_text())["drafters"]["a1"]["sides"]
    side = next(s for s in report if s["module"] == "model.layers.1.mlp.down_proj" and s["side"] == "output")
    low, high = extremes[("model.layers.1.mlp.down_proj", "output")]
    file_ = ranges["modules"]["model.layers.1.mlp.down_proj"]["output"]
    assert (side["min"], side["max"]) == (pytest.approx(low), pytest.approx(high))
    assert side["extent_over_the_files"] == pytest.approx(max(abs(low), abs(high))
                                                          / max(abs(file_["low"]), abs(file_["high"])))
    assert 0 < side["outside_the_files_range"] <= 1                      # the file's narrow range clips its values
    assert "| model.layers.1.mlp.down_proj | output |" in (out / "calibration.md").read_text()


def test_rules_v1_and_v2_by_hand():
    def row(later, earlier, low, high, g=4):
        return {"later": later, "earlier": earlier, "g": g, "kept": {"point": (low + high) / 2, "low": low,
                                                                       "high": high}}

    count = {"comparisons_whole_vocabulary": [
        row("litert+file", "litert", 0.97, 1.01), row("litert-sym+file", "litert", 0.80, 0.90),
        row("a1-held+file", "a1-held", 0.00, 0.04), row("a1-held+own", "a1-held", 0.92, 0.99),
        row("a2-held+file", "a2-held", 0.20, 0.30), row("a2-held+own", "a2-held", 0.40, 0.60),
        row("a1-held+file", "a1-held", 0.9, 1.0, g=8)]}
    r = es.read(count)
    assert r["control_reading"] == "holds" and r["make_copies"]
    a1, a2 = r["drafters"]["a1-held"], r["drafters"]["a2-held"]
    assert a1["v1_reading"] == "the file's ranges erase it" and a1["v2_reading"] == "its own ranges keep it"
    assert a2["v1_reading"] == "the file's ranges cost part of it"
    assert a2["v2_reading"] == "its own ranges keep part of it"
    assert r["beside"]["litert-sym+file of litert"]["low"] == 0.80
    text = es.render_read(r)
    assert "- V1, `a1-held+file` of `a1-held`: 0.020 [0.000, 0.040]: the file's ranges erase it." in text
    assert "to be written" in text
    # Without the control, nothing is read and no copy is written.
    count["comparisons_whole_vocabulary"][0] = row("litert+file", "litert", 0.30, 0.60)
    r = es.read(count)
    assert r["control_reading"] == "does NOT hold" and not r["make_copies"]
    assert r["drafters"]["a1-held"]["v1_reading"] == "not read"
    # The file's ranges that do not cost the drafter half: no copies, whatever its own ranges do.
    count["comparisons_whole_vocabulary"][0] = row("litert+file", "litert", 0.97, 1.01)
    count["comparisons_whole_vocabulary"][2] = row("a1-held+file", "a1-held", 0.45, 0.62)
    r = es.read(count)
    assert r["drafters"]["a1-held"]["v1_reading"] == "the file's ranges cost part of it" and not r["make_copies"]
    count["comparisons_whole_vocabulary"][2] = row("a1-held+file", "a1-held", 0.5, 0.7)
    assert es.read(count)["drafters"]["a1-held"]["v1_reading"] == "the file's ranges do not erase it"
    assert es.read({"comparisons_whole_vocabulary": []})["control_reading"] == "not counted"


def test_a_count_with_a_ranges_file(tiny, table, tmp_path):  # noqa: F811
    from chat_vpa.e1_common import load_target
    from chat_vpa.e1_train import choice_hits, cluster_map, prepare, tokens_per_cycle

    path = tmp_path / "ranges.json"
    path.write_text(json.dumps(_ranges()))
    out = tmp_path / "count"
    assert ec.main(["--model", str(tiny / "model"), "--table", str(table), "--prompts", str(tiny / "prompts.jsonl"),
                    "--drafter", f"a1={tiny / 'a1'}", "--static", f"a1=file:{path}", "--lengths", "2", "4",
                    "--batch-size", "2", "--device", "cpu", "--out", str(out)]) == 0
    result = json.loads((out / "count.json").read_text())
    assert list(result["drafters"]) == ["a1", "a1+file"]
    held = result["drafters"]["a1+file"]
    assert not held["clustered_is_its_own"] and held["static"]["name"] == "a1+file"
    assert set(held["static"]["sides"]) == {f"{g} {s}" for g in ("pre", "q", "o", "mlp", "down", "post")
                                            for s in ("input", "output")}
    # The count is choice_hits inside the context, by hand.
    target, tokenizer = load_target(tiny / "model", "fp32", torch.device("cpu"))
    records, _ = ec.continuations(table, tiny / "prompts.jsonl", tokenizer)
    examples, _ = prepare(records)
    drafter = transformers.Gemma4AssistantForCausalLM.from_pretrained(tiny / "a1", dtype=torch.float32).eval()
    with torch.no_grad(), es.static_activations(drafter, _ranges()["modules"]):
        _, whole, _ = choice_hits(target, drafter, None, 4, examples, 2, tokenizer.pad_token_id or 0,
                                  torch.device("cpu"), 1_024, cluster_map(drafter))
    assert held["whole_vocabulary"]["per_prompt"]["4"] == [list(tokens_per_cycle(h, 4)) for h in whole]
    report = (out / "count.md").read_text()
    assert "| a1+file | sequential, 4 depths | -- | -- | -- (counted with the 8-bit activations of a ranges file" in report
    assert f"| a1+file | {path} |" in report
    with pytest.raises(SystemExit, match="LABEL=NAME:PATH"):
        ec.main(["--model", str(tiny / "model"), "--table", str(table), "--prompts", str(tiny / "prompts.jsonl"),
                 "--drafter", f"a1={tiny / 'a1'}", "--static", "a1=file", "--out", str(out)])
    with pytest.raises(SystemExit, match="which no --drafter gives"):
        ec.main(["--model", str(tiny / "model"), "--table", str(table), "--prompts", str(tiny / "prompts.jsonl"),
                 "--drafter", f"a1={tiny / 'a1'}", "--static", f"a9=file:{path}", "--out", str(out)])
