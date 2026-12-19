from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_ablation_variants_are_single_factor_and_isolated() -> None:
    import run_stage4_ablation as rsa

    variants = {v.variant_id: v for v in rsa.build_ablation_variants()}
    assert len(variants) == 10
    domains = [v.ros_domain_id for v in variants.values()]
    ports = [v.gazebo_port for v in variants.values()]
    assert len(set(domains)) == len(variants)
    assert len(set(ports)) == len(variants)

    v0 = variants["V0_basic_legacy"]
    v1 = variants["V1_angle15"]
    v2 = variants["V2_dotmatrix"]
    v3 = variants["V3_cad_neutral"]
    v4 = variants["V4_cad_mat_light"]
    v5 = variants["V5_basic_s98cam"]
    v6bf = variants["V6_full_blue_freeze"]

    # V0 -> V1: only robot_profile changes (basic -> angle15)
    assert v1.robot_profile == "angle15"
    assert (v1.camera_profile, v1.lighting_profile, v1.side, v1.freeze) == (v0.camera_profile, v0.lighting_profile, v0.side, v0.freeze)
    # V1 -> V2: only robot_profile changes (angle15 -> dotmatrix)
    assert v2.robot_profile == "dotmatrix"
    assert (v2.camera_profile, v2.lighting_profile, v2.side, v2.freeze) == (v0.camera_profile, v0.lighting_profile, v0.side, v0.freeze)
    # V2 -> V3: only robot_profile changes (dotmatrix -> cad neutral)
    assert v3.robot_profile == "cad"
    assert (v3.camera_profile, v3.lighting_profile, v3.side, v3.freeze) == (v0.camera_profile, v0.lighting_profile, v0.side, v0.freeze)
    # V3 -> V4: differentiated materials + realistic lighting (camera unchanged)
    assert (v4.robot_profile, v4.lighting_profile) == ("cad_mat", "realistic")
    assert (v4.camera_profile, v4.side, v4.freeze) == (v0.camera_profile, v0.side, v0.freeze)
    # V0 -> V5: only camera_profile changes (legacy_4p3m -> rm27_s98)
    assert v5.camera_profile == "rm27_s98"
    assert (v5.robot_profile, v5.lighting_profile, v5.side, v5.freeze) == (v0.robot_profile, v0.lighting_profile, v0.side, v0.freeze)
    # V6 combines cad_mat + rm27_s98 + realistic
    assert (v6bf.robot_profile, v6bf.camera_profile, v6bf.lighting_profile) == ("cad_mat", "rm27_s98", "realistic")


def _validate_rate(val: object) -> None:
    if val is None:
        return
    f = float(val)  # type: ignore[arg-type]
    assert 0.0 <= f <= 1.0


def test_ablation_report_schema_when_present() -> None:
    report_path = (
        Path.home()
        / ".gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage4_realism_logs/p4_ablation/ablation_report.json"
    )
    if not report_path.is_file():
        pytest.skip("ablation_report.json not generated yet")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["schema"] == "uprising.radar.stage4_ablation.v1"
    assert data["is_sim_only"] is True
    assert len(data["variants"]) >= 7

    for v in data["variants"]:
        for section in ("config", "eval_e2e", "detection_and_identity", "targeted_retests", "strata_armor_width", "strata_distance", "per_target", "runtime"):
            assert section in v, f"Missing {section} in {v.get('variant_id')}"
        ev = v["eval_e2e"]
        assert ev["frames"] >= 1
        assert ev["P_pairs"] <= ev["M"] <= ev["N"]
        assert ev["P_pairs"] <= ev["G"] <= ev["N"]
        _validate_rate(ev["coverage"])
        _validate_rate(ev["pair_rate"])

        di = v["detection_and_identity"]
        for k in ("car_recall", "armor_recall", "id_accuracy"):
            _validate_rate(di[k])

        tr = v["targeted_retests"]
        for k in ("B3_car_recall", "B1_armor_recall", "raw_7_to_1_rate", "raw_3_to_5_rate"):
            _validate_rate(tr[k])

        for sdict in (v["strata_armor_width"], v["strata_distance"]):
            for info in sdict.values():
                for k in ("car_recall", "armor_recall", "id_acc"):
                    _validate_rate(info[k])

        rt = v["runtime"]
        assert rt["openvino_devices"] is not None
        assert rt["active_wall_s"] > 0.0
