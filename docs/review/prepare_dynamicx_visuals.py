"""Prepare local-only, untextured Gazebo Classic previews from pinned DynamicX URDF."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim/scripts"))
from audit_field_terrain import load_binary_stl_triangles, rpy_to_matrix

COMMIT = "a4b31828bf964e491d3ba5a731d12c1213562feb"
# Hash of paths and member hashes, independent of the ZIP root directory name.
TREE = "873fcb1a16e6c23034e3585082c2ff10a52fe3d06520485c96a0bc000d310a83"
CACHE = Path.home() / ".cache/rm27-radar-assets"


def unpack(archive, dest):
    digest = hashlib.sha256()
    with ZipFile(archive) as z:
        members = {}
        for key in sorted(z.namelist()):
            name = key.partition("/")[2]
            if key.endswith("/") or not (name in ("LICENSE", "package.xml") or
                                         name.startswith(("urdf/", "meshes/"))):
                continue
            if ".." in Path(name).parts or name in members:
                raise ValueError(name)
            digest.update(name.encode() + b"\0" + hashlib.sha256(z.read(key)).digest())
            members[name] = key
        if digest.hexdigest() != TREE:
            raise ValueError(f"Expected rm-controls/rm_description at {COMMIT}")
        dest.mkdir(parents=True, exist_ok=False)
        for name, key in members.items():
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(key))


def origin(node):
    out = np.eye(4)
    if node is not None:
        out[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
        out[:3, :3] = rpy_to_matrix(*np.fromstring(node.get("rpy", "0 0 0"), sep=" "))
    return out


def numbers(values):
    return " ".join(f"{v:.12g}" for v in values)


def pose(matrix):
    r = matrix[:3, :3]
    c = math.hypot(r[0, 0], r[1, 0])
    pitch = math.atan2(-r[2, 0], c)
    if c > 1e-9:
        roll, yaw = math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])
    else:
        roll, yaw = 0, math.atan2(-r[0, 1], r[1, 1])
    if not np.allclose(r, rpy_to_matrix(roll, pitch, yaw), atol=1e-8):
        raise ValueError("Rotation conversion failed")
    return numbers([*matrix[:3, 3], roll, pitch, yaw])


def vertices(path):
    with path.open("rb") as stream:
        header = stream.read(84)
        n = int.from_bytes(header[80:84], "little")
        if path.stat().st_size == 84 + 50 * n:
            return load_binary_stl_triangles(path).reshape(-1, 3)
        stream.seek(0)
        pts = np.array([line.split()[1:] for line in stream if line.lstrip().startswith(b"vertex ")],
                       dtype=float)
        if not len(pts) or len(pts) % 3 or pts.shape[1] != 3:
            raise ValueError(f"Invalid ASCII STL {path}")
        return pts


def preview(urdf, package, name, dest):
    robot = ET.parse(urdf)
    links = {n.get("name"): n for n in robot.findall("link")}
    children = {j.find("child").get("link"): j for j in robot.findall("joint")}
    frames = {"base_link": np.eye(4)}

    def frame(key):
        if key not in frames:
            joint = children[key]
            frames[key] = frame(joint.find("parent").get("link")) @ origin(joint.find("origin"))
        return frames[key]

    sdf = ET.Element("sdf", version="1.6")
    model = ET.SubElement(sdf, "model", name="preview_" + name)
    ET.SubElement(model, "static").text = "true"
    body = ET.SubElement(model, "link", name="base_link")
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    triangles = 0
    meshes = {}
    for key, link in links.items():
        for i, vis in enumerate(link.findall("visual")):
            matrix = frame(key) @ origin(vis.find("origin"))
            target = ET.SubElement(body, "visual", name=f"{key}_{i}")
            ET.SubElement(target, "pose").text = pose(matrix)
            geo = ET.SubElement(target, "geometry")
            item = vis.find("geometry")[0]
            if item.tag == "mesh":
                rel = item.get("filename").removeprefix("package://rm_description/")
                if not rel.startswith("meshes/") or ".." in Path(rel).parts:
                    raise ValueError(rel)
                path = package / rel
                scale = np.fromstring(item.get("scale", "1 1 1"), sep=" ")
                if path not in meshes:
                    meshes[path] = vertices(path)
                pts = meshes[path] * scale
                triangles += len(pts) // 3
                mesh = ET.SubElement(geo, "mesh")
                ET.SubElement(mesh, "uri").text = path.as_uri()
                ET.SubElement(mesh, "scale").text = numbers(scale)
            elif item.tag == "box":
                size = np.fromstring(item.get("size"), sep=" ")
                pts = np.array(list(itertools.product([-0.5, 0.5], repeat=3))) * size
                ET.SubElement(ET.SubElement(geo, "box"), "size").text = numbers(size)
            else:
                raise ValueError(item.tag)
            xyz = pts @ matrix[:3, :3].T + matrix[:3, 3]
            lower = np.minimum(lower, xyz.min(axis=0))
            upper = np.maximum(upper, xyz.max(axis=0))
    # Offset for a table-top inspection only. Wheels need independent contact checks.
    ET.SubElement(body, "pose").text = numbers([0, 0, -lower[2], 0, 0, 0])
    ET.indent(sdf)
    ET.ElementTree(sdf).write(dest, encoding="utf-8", xml_declaration=True)
    return {"visuals": len(body.findall("visual")), "unique_stl": len(meshes),
            "instanced_stl_triangles": triangles, "size_xyz_m": (upper - lower).round(5).tolist(),
            "min_xyz_m": lower.round(5).tolist(), "max_xyz_m": upper.round(5).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=CACHE / "rm_description.zip")
    parser.add_argument("--out", type=Path, default=CACHE / "visuals")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose a new output path to keep earlier previews intact")
    package = out / "share/rm_description"
    unpack(args.archive, package)
    marker = out / "share/ament_index/resource_index/packages/rm_description"
    marker.parent.mkdir(parents=True)
    marker.touch()
    env = dict(os.environ, AMENT_PREFIX_PATH=str(out) + os.pathsep + os.getenv("AMENT_PREFIX_PATH", ""))
    report = {"commit": COMMIT, "license": "share/rm_description/LICENSE", "models": {}}
    for name in ("hero", "standard3", "standard4", "standard5", "sentry"):
        src = package / "urdf" / name / (name + ".urdf.xacro")
        urdf = out / (name + ".urdf")
        subprocess.run(["xacro", str(src), "use_simulation:=false", "roller_type:=simple",
                        "-o", str(urdf)], env=env, check=True)
        path = out / (name + ".sdf")
        report["models"][name] = preview(urdf, package, name, path)
        subprocess.run(["gz", "sdf", "-k", str(path)], check=True, stdout=subprocess.PIPE)
    # Reuse the project camera at close range to inspect five separate shapes.
    world = ET.fromstring("""<sdf version="1.6"><world name="visualtest">
      <scene><ambient>0.30 0.30 0.30 1</ambient><background>0.12 0.14 0.16 1</background>
        <shadows>false</shadows></scene>
      <light type="directional" name="source"><direction>0.6 -0.35 -1</direction>
        <diffuse>0.83 0.83 0.83 1</diffuse></light>
      <include><uri>model://radar_camera</uri><pose>0 0 1.41 0 0.47 0</pose></include>
    </world></sdf>""")
    for i, name in enumerate(report["models"]):
        model = ET.parse(out / (name + ".sdf")).find("model")
        xyz = [1.70 + i // 3 * 1.22, 0.81 - i % 3 * 0.82 - (i // 3) * 0.35, 0]
        ET.SubElement(model, "pose").text = numbers([*xyz, 0, 0, 2.6 if i % 3 != 2 else -2.6])
        world[0].append(model)
    ET.indent(world)
    ET.ElementTree(world).write(out / "preview.world", encoding="utf-8", xml_declaration=True)
    data = json.dumps(report, indent=2, allow_nan=False)
    (out / "inventory.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
