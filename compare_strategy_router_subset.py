"""Isolated timing rerun for two modes only (quality_baseline, router_llm).

Reuses MODES/PROMPTS/run_mode/format_report from compare_strategy_router so the
config stays identical; only the set of modes is narrowed. Purpose: confirm
absolute per-prompt latency without the full 70-search sweep loading the box.
"""
from __future__ import annotations

from datetime import datetime

import compare_strategy_router as base

SUBSET = ["quality_baseline", "router_llm"]


def main() -> None:
    base.OUTPUT_DIR.mkdir(exist_ok=True)
    results_by_mode = {}
    for mode_name in SUBSET:
        print(f"Running mode: {mode_name}", flush=True)
        results_by_mode[mode_name] = base.run_mode(mode_name, base.MODES[mode_name])

    report = base.format_report(results_by_mode)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = base.OUTPUT_DIR / f"strategy_router_subset_{stamp}.txt"
    output_path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
