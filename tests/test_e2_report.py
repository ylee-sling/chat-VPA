# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""The pilot's reading (chat_vpa/e2_report.py; docs/e2.md, Section 8.2) on hand-made counts and curves."""

from __future__ import annotations

import json

from chat_vpa import e2_report as rp


def _count(tokens: float, cost: float | None = 1.4, g: int = 15) -> dict:
    reading = {"tokens_per_cycle": tokens, "tokens_per_cycle_interval": [tokens - 0.1, tokens + 0.1]}
    if cost is not None:
        reading.update(cycle_cost_steps=cost, predicted_speedup=tokens / cost,
                       predicted_speedup_interval=[(tokens - 0.1) / cost, (tokens + 0.1) / cost])
    return {"best_g": g, "g": {str(g): reading}}


def _training(*dev: float) -> dict:
    steps = [0, 500, 1000, 1500, 2000, 2500, 3000][:len(dev)]
    return {"evaluations": [{"step": s, "heldout_loss": 1.0, "prompts": 64,
                             "dev": {"prompts": 64, "slot_agreement": [0.5], "tokens_per_cycle_g7": v - 0.2,
                                     "tokens_per_cycle_g15": v}} for s, v in zip(steps, dev, strict=True)]}


def test_the_pilots_reading_follows_the_registered_rules():
    assert (rp.TARGET, rp.BAR_A1, rp.RISE) == (2.0, 1.350, 1.05)
    go = rp.verdict(_count(2.8), _training(1.0, 2.0, 2.5, 2.7, 2.8))
    assert go["verdict"] == "P-GO" and go["predicted_speedup"] == 2.8 / 1.4 and go["g"] == 15
    assert rp.verdict(_count(2.79), None)["verdict"] == "P-EXTEND"            # just below 2.0, above Google's drafter
    # Below Google's drafter: extended only while the development curve still rises by more than 5% over the
    # last third (the evaluation at or before step 2,000 of 3,000 against the last).
    rising = rp.verdict(_count(1.8), _training(1.0, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8))
    assert rising["verdict"] == "P-EXTEND" and rising["rising"] and abs(rising["rise_over_the_last_third"] - 1.8 / 1.6) < 1e-9
    flat = rp.verdict(_count(1.8), _training(1.0, 1.5, 1.7, 1.75, 1.76, 1.79, 1.8))
    assert flat["verdict"] == "P-STOP" and flat["rising"] is False and abs(flat["rise_over_the_last_third"] - 1.8 / 1.76) < 1e-9
    assert rp.verdict(_count(1.8), None)["verdict"] == "P-EXTEND"            # no curve: flatness cannot be read
    assert rp.verdict(_count(1.9), _training(1.0, 1.9, 1.9, 1.9))["verdict"] == "P-EXTEND"     # 1.357: at least 1.35
    assert rp.verdict(None, None)["verdict"] == "not read"
    assert rp.verdict(_count(3.0, cost=None), None)["verdict"] == "not read"   # no measured cost: no prediction


def test_the_page_reports_what_exists_and_what_is_missing(tmp_path, capsys):
    text, reading = rp.render(tmp_path)
    assert reading["verdict"] == "not read" and "Stage 0: no reading yet" in text and "The decode table: not run" in text
    (tmp_path / "KILLED").write_text("Stage 0 failed its gate.\n- **K0-3: FAIL**\n")
    (tmp_path / "count/dev-fp32").mkdir(parents=True)
    (tmp_path / "count/dev-fp32/count.json").write_text(json.dumps({"summary": _count(2.8)}))
    (tmp_path / "count/dev-fp32/count.md").write_text("# E2 count: stand-in\n")
    (tmp_path / "train").mkdir()
    (tmp_path / "train/summary.json").write_text(json.dumps(_training(1.0, 2.0, 2.8)))
    assert rp.main(["--out", str(tmp_path), "--write"]) == 0
    page = capsys.readouterr().out
    assert "stopped at a kill-gate" in page and "K0-3: FAIL" in page and "# E2 count: stand-in" in page
    assert "**2.000 [1.929, 2.071] times the model alone, *predicted***" in page and "**P-GO**" in page
    assert "No sealed test set" not in page                     # no manifest: nothing is claimed about the test set
    assert json.loads((tmp_path / "report.json").read_text())["verdict"] == "P-GO"
    assert (tmp_path / "report.md").read_text().startswith("# E2 overnight run")
