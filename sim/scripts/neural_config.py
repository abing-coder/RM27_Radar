"""Validate a locally trained pair of detectors before selecting them for Gazebo."""
import hashlib
import json
from pathlib import Path
import sys

import yaml


def select_models(config, folder, localization="legacy"):
    if localization not in ("legacy", "crown", "fused"):
        raise ValueError("Unknown simulation localization mode")
    folder = folder.resolve()
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["car_hw"] != [480, 768] or manifest["roi"] != 160:
        raise ValueError("Unexpected shared neural input dimensions")
    for name, names in (("car", ["car"]), ("armor", [c + i for c in "BR" for i in "123457"])):
        for ext in ("xml", "bin", "yaml"):
            file = folder / f"{name}.{ext}"
            if hashlib.sha256(file.read_bytes()).hexdigest() != manifest["hashes"][file.name]:
                raise ValueError(f"Neural model checksum mismatch: {file}")
        if yaml.safe_load((folder / f"{name}.yaml").read_text())["names"] != names:
            raise ValueError(f"Unexpected class order: {name}")
    config["paths"]["models"].update(car=str(folder / "car.xml"), armor_batch=str(folder / "armor.xml"))
    config["inference"]["car_img_size"] = manifest["car_hw"]
    config["algorithm"]["armor_roi"]["size"] = manifest["roi"]
    config["algorithm"]["vehicle_tracker"]["associate_plate_team"] = True
    if localization != "legacy":
        config["projection"]["point_source"] = "shared_" + localization


if __name__ == "__main__":
    path, model_dir = map(Path, sys.argv[1:3])
    config = yaml.safe_load(path.read_text())
    select_models(config, model_dir, sys.argv[3] if len(sys.argv) == 4 else "legacy")
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
