"""Build version-matched, offline FlyWire v630 display geometry. See docs/3D_API.md."""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
from xml.etree import ElementTree
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

RAW = Path("outputs/3d/research")
OUT = Path("outputs/3d/atlas")


def display(nm):
    return (nm - [491500, 252500, 141000]) * [0.001, -0.001, -0.001]


def rows(table):
    with gzip.open(RAW / (table + ".csv.gz"), "rt") as stream:
        yield from csv.DictReader(stream)


def annotations(ids, wanted):
    positions = {}
    for r in rows("coordinates"):
        index = r["root_id"]
        if index not in positions:
            positions[index] = np.fromstring(r["position"][1:-1], sep=" ")
    points = display(np.array([positions[i] for i in ids]))
    cells = {i: {"name": "", "nt": ""} for i in wanted}
    for r in rows("classification"):
        if r["root_id"] in cells:
            cells[r["root_id"]]["name"] = (
                r["cell_type"] or r["hemibrain_type"] or r["class"] or r["super_class"]
            )
    for r in rows("neurons"):
        if r["root_id"] in cells:
            cells[r["root_id"]]["nt"] = r["nt_type"]
    cells["720575940660219265"]["name"] = "MN9"
    return points, cells


def segments(root_id, trim=3.6, step=5.0):
    """Prune short tips, keep junctions and thin single-child chains along the tree."""
    data = (RAW / (root_id + ".skel")).read_bytes()
    n, m = struct.unpack_from("<II", data)
    if n != m + 1 or len(data) != 8 + n * 16 + m * 8:
        raise ValueError(root_id)
    xyz = np.frombuffer(data, "<f4", n * 3, 8).reshape(-1, 3)
    a, b = np.frombuffer(data, "<u4", 2 * m, 8 + 12 * n).reshape(-1, 2).T
    if np.any(a >= n) or np.any(b >= n) or len(np.unique(b)) != m:
        raise ValueError(root_id)
    parent = np.arange(n)
    parent[b] = a
    distance = np.linalg.norm(xyz - xyz[parent], axis=1) * 0.001
    # Each leaf reports the longest path to a descendant tip, bottom-up.
    pending = np.bincount(a, minlength=n)
    queue = np.flatnonzero(pending == 0).tolist()
    pending, par, dist = pending.tolist(), parent.tolist(), distance.tolist()
    height = [0.0] * n
    for child in queue:
        p = par[child]
        if child == p:
            continue
        height[p] = max(height[p], height[child] + dist[child])
        pending[p] -= 1
        if pending[p] == 0:
            queue.append(p)
    if len(queue) != n:
        raise ValueError("cycle in " + root_id)
    h = np.array(height)
    # Include the last edge across the trim threshold, even on a long terminal edge.
    live = (h + distance >= min(trim, h.max() * 0.15)) | (np.arange(n) == parent)
    degree = np.bincount(a[live[b]], minlength=n)
    keep = live & (
        (degree != 1) | (np.arange(n) == parent) | (h // step != h[parent] // step)
    )
    # Contract only paths to an existing ancestor. Never join two separate branches.
    jump = np.where(keep, np.arange(n), parent)
    while not keep[jump].all():
        jump = jump[jump]
    end = b[keep[b]]
    start = jump[parent[end]]
    if not len(end):
        raise ValueError("degenerate skeleton " + root_id)
    return display(xyz[np.column_stack((start, end)).ravel()])


def regions():
    with zipfile.ZipFile(RAW / "areas.zip") as archive:
        for fname in sorted(archive.namelist()):
            if "/" not in fname and fname.endswith(".ply"):
                mesh = trimesh.load(io.BytesIO(archive.read(fname)), file_type="ply")
                if mesh.volume < 0:
                    mesh.invert()
                yield Path(fname).stem, display(mesh.triangles.reshape(-1, 3))


def local(node):
    transform = np.eye(4)
    transform[:3, 3] = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
    quat = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
    transform[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    return transform


def body():
    """FlyGym v1.2.1 visual mesh assembly, head centred by a display transform."""
    xml = ElementTree.parse(RAW / "fly1.xml")
    assets = {a.get("name"): a for a in xml.findall("./asset/mesh")}
    pose = yaml.safe_load((RAW / "pose.yaml").read_text())["joints"]
    parts = {}

    def visit(node, parent):
        frame = parent @ local(node)
        for joint in node.findall("joint"):
            angle = np.deg2rad(pose.get(joint.get("name"), 0))
            if angle:
                axis = np.fromstring(joint.get("axis"), sep=" ")
                assert np.allclose(local(joint)[:3, 3], 0)
                frame[:3, :3] = (
                    frame[:3, :3] @ Rotation.from_rotvec(angle * axis).as_matrix()
                )
        for geom in node.findall("geom[@mesh]"):
            asset = assets[geom.get("mesh")]
            mesh = trimesh.load(RAW / "mesh" / Path(asset.get("file")).name)
            mesh.apply_transform(
                np.diag([*np.fromstring(asset.get("scale"), sep=" "), 1])
            )
            if mesh.volume < 0:
                mesh.invert()
            if len(mesh.faces) > 200:
                mesh = mesh.simplify_quadric_decimation(
                    face_count=max(160, len(mesh.faces) // 5)
                )
            mesh.apply_transform(frame @ local(geom))
            parts[geom.get("name")] = mesh
        for child in node.findall("body"):
            visit(child, frame)

    visit(xml.find("worldbody"), np.eye(4))
    center = parts["Head"].bounds.mean(axis=0)
    for name, mesh in parts.items():
        # mm to display μm, enlarged slightly to fit the separate FlyWire specimen.
        xyz = (mesh.triangles.reshape(-1, 3) - center)[:, [1, 2, 0]] * 1150
        yield name, xyz


def write(name, parts, key="name"):
    metadata = []
    start = 0
    path = OUT / (name + ".bin")
    with path.with_suffix(".tmp").open("wb") as f:
        for label, xyz in parts:
            if not np.isfinite(xyz).all() or xyz.shape[1] != 3 or not len(xyz):
                raise ValueError(label)
            metadata.append({key: label, "start": start, "count": len(xyz)})
            np.asarray(xyz, dtype="<f4").tofile(f)
            start += len(xyz)
        print(name, len(metadata), start, f.tell(), flush=True)
        if f.tell() > 30 * 1024**2:
            raise ValueError("Exceeds local server size limit: " + name)
    path.with_suffix(".tmp").replace(path)
    return metadata


def output_polarity():
    """Use complete outgoing rows, including all silent targets, across all six packs."""
    common, hashes = None, []
    ref = np.load("data/pack/v630/neuron_ids.npy")
    for name in ["v630", *(f"v630-shuffled-seed{i}" for i in range(5))]:
        folder = Path("data/pack") / name
        if not np.array_equal(np.load(folder / "neuron_ids.npy"), ref):
            raise ValueError(f"{name}: ID order changed")
        arrays = json.loads((folder / "manifest.json").read_text())["arrays"]
        text = "".join(f"{k} {arrays[k]['sha256']}\n" for k in sorted(arrays))
        hashes.append(hashlib.sha256(text.encode()).hexdigest())
        ptr = np.load(folder / "row_ptr.npy")
        values = np.sign(np.load(folder / "signed_counts.npy"))
        rows = np.flatnonzero(np.diff(ptr))
        lo = np.minimum.reduceat(values, ptr[rows])
        hi = np.maximum.reduceat(values, ptr[rows])
        signs = np.full(len(ref), "?", dtype="U1")
        signs[rows[lo > 0]] = "+"
        signs[rows[hi < 0]] = "-"
        current = "".join(signs)
        if common is not None and common != current:
            raise ValueError(f"{name}: requires pack-specific output signs")
        common = current
    return common, hashes


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ids = list(map(str, np.load("data/pack/v630/neuron_ids.npy")))
    wanted = (RAW / "wanted.txt").read_text().split()
    extra = (RAW / "background.txt").read_text().split()
    selected = wanted + extra
    assert len(ids) == len(set(ids)) == 127400
    assert len(selected) == len(set(selected)) and set(selected) <= set(ids)
    points, cells = annotations(ids, selected)
    signs, hashes = output_polarity()
    write("points", [("v630", points)])
    brain = trimesh.load(RAW / "brain.ply")
    write("brain", [("brain", display(brain.triangles.reshape(-1, 3)))])
    meta = dict(
        ids=ids,
        signs=signs,
        packHashes=hashes,
        cells=cells,
        regions=write("regions", regions()),
        body=write("body", body()),
        version="630",
        experimentCount=len(wanted),
    )
    meta["fibers"] = write("fibers", ((i, segments(i)) for i in selected), "id")
    (OUT / "atlas.tmp").write_text(json.dumps(meta, separators=(",", ":")))
    (OUT / "atlas.tmp").replace(OUT / "atlas.json")


if __name__ == "__main__":
    main()
