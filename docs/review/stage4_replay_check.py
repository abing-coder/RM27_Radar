"""Recompute all 54 P3 link scenarios. The original logs are only read."""
import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim/scripts"))
from rule_replay_2027 import replay_stage_b_jsonl


def check(root):
    saved = json.loads((root / "p3_rule_replay_matrix.json").read_text())["runs"]
    fields = ("tx_sent", "tx_delivered", "tx_dropped", "rx_gt_known_samples",
              "rx_gt_unknown_samples", "opponent_union_vulnerable_s_lower",
              "opponent_union_vulnerable_s_upper", "double_vulnerability_unlocks")
    for side, rep in product(("blue", "red"), (1, 2, 3)):
        name = f"V6_{side}_patrol_rep{rep}"
        run = root / "p3_v6_runs" / name
        original = {(x["delay_ms"], x["loss"]): x["result"]["rule_replay"]
                    for x in saved[name]}
        for delay, loss in product((0, 130, 200), (0.0, 0.01, 0.03)):
            old = original.get((delay, loss))
            replay = replay_stage_b_jsonl(
                run / "eval.jsonl", gt_jsonl_path=run / "eval.gt.jsonl",
                link_delay_ms=delay, packet_loss_rate=loss, seed=42, tx_rate_hz=4.8,
            )["rule_replay"]
            if old is not None:
                for field in (*fields, "per_target"):
                    if old[field] != replay[field]:
                        raise ValueError((name, delay, loss, field))
            if replay["side"] != side[0].upper() or not replay["aggregated_progress_valid"]:
                raise ValueError(name)
            yield dict(run=name, delay_ms=delay, loss_pct=round(loss * 100),
                       in_original=int(old is not None), **{k: replay[k] for k in fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="stage4_recheck_logs directory")
    rows = list(check(parser.parse_args().root))
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
