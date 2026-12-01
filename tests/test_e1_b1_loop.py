# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""B1's decoding loop (``e1_b1.block_drafter``, ``e1_decode.BlockCandidates``; docs/e1.md, Section 11.19) on the
tiny target in float32: the drafter's view shares every weight of the target and leaves its module tree the
released model's (a hook on the view never fires for the target); B1 on the view is B1 built in place, as its
count builds it; the drafter's cache, built from the target's after its prefill inside ``generate``, holds the
backbone's keys and values where a window reads them (the sliding layers' older positions zeros) and drafts what a
cache of this repository's prefill drafts; every cycle of the loop drafts what the count's drafter drafts after
the same prefix, so the loop's tokens per cycle are the count's along the continuation; the arm is token-identical
to the model alone, with one drafter call and one target pass per cycle; the command line, its refusals, and R8
read from a table worked out by hand. Where two computations of the same keys are compared (the target's or the
fused commits' against this repository's one-pass prefill), ``rtol=1e-4, atol=1e-5``: ``test_block_dfm``'s
tolerance, for its reason (the order of float32 sums differs with the rows of a pass)."""

from __future__ import annotations

import json

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4AssistantForCausalLM"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4 drafter", allow_module_level=True)

from test_e1_measure import _table, tiny  # noqa: E402,F401  (the tiny target with a chat template, a1, prompts)

from chat_vpa import e1_b1  # noqa: E402
from chat_vpa import e1_decode as de  # noqa: E402
from chat_vpa import e1_readings as rd  # noqa: E402
from chat_vpa.e1_common import chat_ids, load_target  # noqa: E402

B, MAX_NEW = 4, 24
CPU = torch.device("cpu")
CLOSE = {"rtol": 1e-4, "atol": 1e-5}           # two float32 computations of the same keys (the module docstring)


def _run(tiny, path, scale=0.05, seed=3):  # noqa: F811
    """A finished B1 run: its ``last.pt`` with random non-zero adapters on the tiny target, B = 4."""
    from chat_vpa.backbone import RealizerSpec, load_gemma4
    from chat_vpa.data import HFTokenizer
    from chat_vpa.runtime import save_checkpoint

    model, hf = load_gemma4(str(tiny / "model"), dtype=torch.float32)
    cfg = e1_b1.B1Config(block_size=B, lora_rank=4, lora_alpha=4.0, steps=4)
    spec = RealizerSpec(mask_id=HFTokenizer(hf).mask_id, lora_rank=4, lora_alpha=4.0)
    block_model = e1_b1._build(model, spec, cfg)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in block_model.trainable_parameters():
            parameter.add_(scale * torch.randn(parameter.shape, generator=generator))
    save_checkpoint(path / "last.pt", {"stage": e1_b1.STAGE, "step": cfg.steps, "config": cfg.to_dict(),
                                       "spec": {**spec.to_dict(), "lora_targets": list(spec.lora_targets)},
                                       "trainable": block_model.realizer.trainable_state()})
    return path


@pytest.fixture(scope="module")
def run(tiny, tmp_path_factory):  # noqa: F811
    return _run(tiny, tmp_path_factory.mktemp("e1-b1-loop") / "b1")


def _in_place(tiny, run):  # noqa: F811
    """B1 as its count builds it: in place on a load of its own (``e1_b1._build``)."""
    from chat_vpa.backbone import RealizerSpec, load_gemma4

    model, _ = load_gemma4(str(tiny / "model"), dtype=torch.float32)
    payload = torch.load(run / "last.pt", weights_only=True)
    cfg = e1_b1.B1Config.from_dict(payload["config"])
    return e1_b1._build(model, RealizerSpec.from_dict(payload["spec"]), cfg, payload).eval()


def _count_drafter(block_model, hf):
    """The count's drafter (``e1_b1.count``): B tokens at K = 1, prefix order, at temperature 0, in float32."""
    from chat_vpa.block_sampler import BlockSamplerConfig
    from chat_vpa.data import HFTokenizer
    from chat_vpa.e1_bridge import block_drafter

    ids = HFTokenizer(hf)
    cfg = BlockSamplerConfig(B, 1, "cosine", "prefix", 0.0, 0.0)
    return block_drafter(block_model, cfg, [ids.pad_id, ids.bos_id], CPU, precise=True)


def test_the_view_shares_every_weight_and_leaves_the_target_the_released_model(tiny, run):  # noqa: F811
    from chat_vpa.backbone import LoRALinear, ModulatedNorm

    target, hf = load_target(tiny / "model", "fp32", CPU)
    ids = torch.tensor([chat_ids(hf, "Say yes.")])
    with torch.no_grad():
        before = target(ids).logits
    names = [n for n, _ in target.named_parameters()]
    drafter = e1_b1.block_drafter(target, run, hf)
    realizer = drafter.block.realizer
    text = target.model.language_model
    assert not any(isinstance(m, (LoRALinear, ModulatedNorm)) for m in target.modules())
    assert [n for n, _ in target.named_parameters()] == names
    with torch.no_grad():
        assert torch.equal(target(ids).logits, before)
    own = {id(p) for p in realizer.parameters()}
    assert all(id(p) in own for p in text.parameters()) and id(target.lm_head.weight) in own
    trained = [p for p in realizer.parameters() if p.requires_grad]
    assert trained and not any(id(p) in {id(q) for q in target.parameters()} for p in trained)
    view = realizer.text.layers[0]
    assert view is not text.layers[0] and view.self_attn is not text.layers[0].self_attn
    assert isinstance(view.self_attn.q_proj, LoRALinear) and view.self_attn.q_proj.base is text.layers[0].self_attn.q_proj
    assert view.mlp.down_proj.base is text.layers[0].mlp.down_proj and realizer.text.embed_tokens is text.embed_tokens
    calls = []
    handle = view.register_forward_hook(lambda *a: calls.append(1))
    with torch.no_grad():
        target(ids)
    handle.remove()
    assert calls == []
    assert drafter.step == 4 and drafter.block_size == B and drafter.config is target.config
    assert drafter.generation_config.num_assistant_tokens == B


def test_b1_on_the_view_drafts_what_b1_built_in_place_drafts(tiny, run):  # noqa: F811
    target, hf = load_target(tiny / "model", "fp32", CPU)
    drafter = e1_b1.block_drafter(target, run, hf)
    in_place = _in_place(tiny, run)
    count = _count_drafter(in_place, hf)
    for text in ("Name a colour.", "Count to five, slowly.", "Say yes."):
        prefix = chat_ids(hf, text) + [17, 23]
        cache = drafter.block.prefill([prefix])
        mine = drafter(cache, None, torch.tensor([prefix[-1]]))
        assert mine.shape == (1, B) and mine[0].tolist() == count([prefix])[0]
        t, h = torch.zeros(1), torch.ones(1)
        slots, masked = torch.full((1, B), drafter.block.realizer.spec.mask_id), torch.ones(1, B, dtype=torch.bool)
        with torch.no_grad():
            hidden = [m.fused_pass(m.prefill([prefix]), None, torch.tensor([prefix[-1]]), slots, masked, t, h)
                      for m in (drafter.block, in_place)]
        assert torch.equal(hidden[0], hidden[1])


def _decode(target, drafter, ids, g, max_new=MAX_NEW):
    """``decode_once`` of b1:g, with what the drafter saw: its cache as first built from the target's (and the
    target's cache's lengths then), and each cycle's committed length and drafts."""
    seen = {"cycles": []}
    build = drafter.cache_from_target

    def recording(past_key_values, length):
        seen["held"] = [int(layer.keys.shape[2]) for layer in past_key_values.layers]
        cache = build(past_key_values, length)
        seen["keys"] = {i: k.clone() for i, k in cache.keys.items()}
        seen["values"] = {i: v.clone() for i, v in cache.values.items()}
        return cache

    def after(module, args, output):
        cache, _, anchor = args
        seen["cycles"].append((int(cache.lengths[0]), int(anchor[0]), output[0].tolist()))

    drafter.cache_from_target = recording
    handle = drafter.register_forward_hook(after)
    try:
        record = de.decode_once(target, drafter, ids, de.Arm("mtp", g, "b1", False), max_new)
    finally:
        handle.remove()
        del drafter.cache_from_target
    return record, seen


def test_the_loop_is_exact_and_each_cycle_drafts_what_the_count_drafts(tiny, run):  # noqa: F811
    from chat_vpa.e1_bridge import simulate

    target, hf = load_target(tiny / "model", "fp32", CPU)
    drafter = e1_b1.block_drafter(target, run, hf)
    count = _count_drafter(_in_place(tiny, run), hf)
    realizer = drafter.block.realizer
    window, accepted, cut = realizer.window, 0, 0
    prompts = [chat_ids(hf, text) for text in ("Name a colour.", "Count to five, slowly.", "Say yes.")]
    for prompt in [*prompts, [hf.bos_token_id, 7, 9]]:                   # the last is shorter than the window
        ids = torch.tensor([prompt])
        reference = de.decode_once(target, None, ids, de.Arm("ar", 0, "ar", False), MAX_NEW)["tokens"]
        for g in (2, B):
            record, seen = _decode(target, drafter, ids, g)
            y = record["tokens"]
            assert y == reference                                            # R1: token-identical in float32
            cycles = record["target_passes"] - 1                             # the first pass is the prefill
            assert record["drafter_passes"] == len(seen["cycles"]) <= cycles
            # every cycle drafts after the accepted prefix, what the count's drafter drafts after it
            for committed, anchor, drafts in seen["cycles"]:
                prefix = prompt + y[: committed + 1 - len(prompt)]
                assert prefix[-1] == anchor and len(prefix) == committed + 1
                assert drafts == count([prefix])[0]
            # so the loop's walk is the count's along the continuation after the first token, G drafts a cycle
            (trace,) = simulate([prompt + y[:1]], [y[1:]], lambda p, g=g: [d[:g] for d in count(p)], 1)
            assert trace.cycles == cycles and sum(trace.gained) == len(y) - record["first_tokens"]
            accepted += sum(trace.accepted)
        # the cache built from the target's after its prefill: the backbone's keys where a window reads them
        _, seen = _decode(target, drafter, ids, B)
        reference_cache = drafter.block.prefill([prompt + [reference[0]]])
        for i in range(realizer.num_kv_layers):
            sliding = realizer.layer_types[i] == "sliding_attention"
            held = min(window - 1, len(prompt)) if sliding else len(prompt)
            assert seen["held"][i] == held
            cut += held < len(prompt)
            for got, want in ((seen["keys"][i], reference_cache.keys[i]), (seen["values"][i], reference_cache.values[i])):
                assert got.shape == want.shape
                torch.testing.assert_close(got[:, :, -held:], want[:, :, -held:], **CLOSE)
                assert not got[:, :, : len(prompt) - held].any()
    assert accepted > 0 and cut > 0              # drafts were accepted somewhere; some sliding layers were cut


def test_with_every_draft_accepted_the_commits_keep_the_drafters_cache_the_backbones(tiny, run):  # noqa: F811
    """The tiny target accepts few of B1's drafts, so here the drafter hands the loop the target's own continuation
    (its real drafts are recorded): every cycle commits G + 1 tokens, and after each one the drafter's cache must
    still be the backbone's prefill of the accepted prefix where a window reads it."""
    target, hf = load_target(tiny / "model", "fp32", CPU)
    drafter = e1_b1.block_drafter(target, run, hf)
    count = _count_drafter(_in_place(tiny, run), hf)
    realizer = drafter.block.realizer
    for text in ("Count to five, slowly.", "Say yes."):
        prompt = chat_ids(hf, text)
        ids = torch.tensor([prompt])
        y = de.decode_once(target, None, ids, de.Arm("ar", 0, "ar", False), MAX_NEW)["tokens"]
        length = len(prompt)
        for g in (2, B):
            seen = []

            def oracle(cache, commit, anchor, y=y, seen=seen, p=length):
                drafts = type(drafter).forward(drafter, cache, commit, anchor)
                done = int(cache.lengths[0]) + 1 - p                          # tokens of y accepted so far
                seen.append((done, drafts[0].tolist(), {i: k.clone() for i, k in cache.keys.items()},
                             {i: v.clone() for i, v in cache.values.items()}))
                ahead = (y[done:] + drafts[0].tolist())[:B]
                return torch.tensor([ahead])

            drafter.forward = oracle
            try:
                record = de.decode_once(target, drafter, ids, de.Arm("mtp", g, "b1", False), MAX_NEW)
            finally:
                del drafter.forward
            assert record["tokens"] == y
            assert [done for done, *_ in seen] == list(range(1, len(y) - 1, g + 1))[: len(seen)]
            assert record["target_passes"] - 1 == len(seen) + (len(y) - 1 - seen[-1][0] > g)
            for done, drafts, keys, values in seen:
                prefix = prompt + y[:done]
                assert drafts == count([prefix])[0]
                want = drafter.block.prefill([prefix])
                for i in range(realizer.num_kv_layers):
                    real = realizer.window - 1 if realizer.layer_types[i] == "sliding_attention" else len(prompt)
                    start = len(prompt) - real                                 # zeros before it: never read
                    for got, ref in ((keys[i], want.keys[i]), (values[i], want.values[i])):
                        assert got.shape == ref.shape == (1, ref.shape[1], len(prefix) - 1, ref.shape[3])
                        torch.testing.assert_close(got[:, :, start:], ref[:, :, start:], **CLOSE)


def test_the_command_line_and_its_refusals(tiny, run, tmp_path):  # noqa: F811
    out = tmp_path / "decode"
    assert de.main(["--model", str(tiny / "model"), "--drafter", f"a1={tiny / 'a1'}", "--drafter", f"b1={run}",
                    "--prompts", str(tiny / "prompts.jsonl"), "--arms", "ar", "a1:2", "b1:2", "b1:4",
                    "--max-new-tokens", str(MAX_NEW), "--dtype", "fp32", "--device", "cpu", "--warmup", "1",
                    "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    arms = summary["arms"]
    assert arms["b1-2"]["exact"] == arms["b1-4"]["exact"] == 3 and summary["drafters"]["b1"] == str(run)
    records = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
    b1 = [r for r in records if r["arm"].startswith("b1-")]
    assert all(0 < r["drafter_passes"] <= r["target_passes"] - 1 for r in b1)
    assert arms["b1-4"]["drafter_passes"] == sum(r["drafter_passes"] for r in b1 if r["arm"] == "b1-4")
    # the refusals: drafts beyond the block, the accepted-prefix variant, an unfinished run, another precision
    target, hf = load_target(tiny / "model", "fp32", CPU)
    drafter = e1_b1.block_drafter(target, run, hf)
    ids = torch.tensor([chat_ids(hf, "Say yes.")])
    with pytest.raises(ValueError, match="drafts 4 tokens a cycle, not 8"):
        de.decode_once(target, drafter, ids, de.Arm("mtp", 8, "b1", False), 8)
    with pytest.raises(ValueError, match="drop ':clean'"):
        de.decode_once(target, drafter, ids, de.Arm("mtp", 2, "b1", True), 8)
    payload = torch.load(run / "last.pt", weights_only=True)
    unfinished = tmp_path / "unfinished"
    unfinished.mkdir()
    torch.save({**payload, "step": 2}, unfinished / "last.pt")
    with pytest.raises(ValueError, match="at step 2 of 4: the final checkpoint is measured"):
        e1_b1.block_drafter(target, unfinished, hf)
    assert e1_b1.is_b1_run(run) and not e1_b1.is_b1_run(tiny / "a1") and not e1_b1.is_b1_run(tmp_path)
    half, _ = load_target(tiny / "model", "bf16", CPU)
    with pytest.raises(ValueError, match="runs in float32"):
        e1_b1.block_drafter(half, run, hf)
    with pytest.raises(SystemExit, match="runs in float32"):
        de.main(["--model", str(tiny / "model"), "--drafter", f"b1={run}", "--prompts", str(tiny / "prompts.jsonl"),
                 "--arms", "ar", "b1:2", "--dtype", "bf16", "--device", "cpu", "--out", str(tmp_path / "half")])
    with pytest.raises(ValueError, match="not a block drafter"):
        de._block_class()(de.load_assistant(tiny / "a1", "fp32", CPU), target.get_input_embeddings(),
                          target.generation_config)


def test_r8_and_the_count_beside_it_by_hand(tmp_path):
    plan = {"ar": (21, 2.0), "a1-2": (11, 1.25), "a1-2-clean": (11, 1.2), "a2-4": (7, 1.25), "a30-6": (8, 1.1),
            "b1-4": (9, 1.3), "b1-16": (8, 1.0)}
    table = _table(tmp_path / "t", plan)
    count = {"gate": {"tokens_per_cycle": 2.943, "interval": [2.860, 3.037]}, "block_size": 16}
    r = rd.read_block(table, count)
    # 20 tokens per prompt after the first; decode rate = 20 / seconds: ar 10, a1-2 16, a1-2-clean 16.67, a2-4 16,
    # a30-6 18.18, b1-4 15.38, b1-16 20. Identical prompts: every interval is its point.
    assert r["r2"]["b1"]["best_g"] == 16 and r["r2"]["b1"]["speedup"] == pytest.approx(2.0)
    rows = {(x["reference"], x["keys"]): x for x in r["against"]}
    (r8,) = [x for x in r["against"] if x["registered"]]
    assert r8["reference"] == "a1-2" and r8["keys"] == "Transformers'"
    assert r8["ratio"]["point"] == pytest.approx(20 / 16) and r8["reading"] == "b1 pays over a1 clearly"
    assert rows[("a1-2-clean", "accepted prefix")]["ratio"]["point"] == pytest.approx(1.2)
    assert rows[("a30-6", "one-pass loop")]["ratio"]["point"] == pytest.approx(1.1)
    assert not rows[("a2-4", "Transformers'")]["registered"]
    assert r["count"] == {"tokens_per_cycle": 2.943, "interval": [2.860, 3.037], "block_size": 16,
                          "loop": pytest.approx(20 / 7), "loop_arm": "b1-16"}
    text = rd.render_block(r)
    assert "**R8**, B1 at G = 16 against a1-2: decode rate ratio 1.250 [1.250, 1.250]: b1 pays over a1 clearly" in text
    assert "beside it (described), B1 against a30-6 (A3's one-pass loop): 1.100 [1.100, 1.100]: b1 pays over a30 " \
           "clearly" in text
    assert "B1 against a1-2-clean (the accepted prefix's keys): 1.200" in text
    assert "2.943 [2.860, 3.037] tokens per cycle; in the loop (b1-16): 2.857" in text
    (tmp_path / "count.json").write_text(json.dumps(count))
    assert rd.main(["b1", "--table", str(table), "--count", str(tmp_path / "count.json"), "--out",
                    str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "b1.md").exists() and json.loads((tmp_path / "o" / "b1.json").read_text())["count"]
    lone = _table(tmp_path / "lone", {"ar": (21, 2.0), "a2-4": (7, 1.25), "b1-4": (9, 1.3)})
    with pytest.raises(SystemExit, match="R8 cannot be read"):
        rd.main(["b1", "--table", str(lone), "--out", str(tmp_path / "o2")])
