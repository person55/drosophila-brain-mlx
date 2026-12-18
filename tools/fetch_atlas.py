"""Fetch versioned display inputs for EXP-01. Reuse prior downloads."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import csv, gzip, hashlib, struct, time, xml.etree.ElementTree as ET
import numpy as np
import pyarrow.parquet as pq
from lif.control_demo import MN9
from lif.stimulus_flybrain import RIGHT_SUGAR_GRN_IDS

p = Path("outputs/3d/research")
GH = "https://raw.githubusercontent.com/"
FLY = GH + "NeLy-EPFL/flygym/c7affce924cb1c6add16619adf83be5c6b223e89/"
BRAIN = GH + "navis-org/navis-flybrains/1c38ba6420449f6ab879c18f2a44bdc75548cc28/"
REGIONS = GH + "navis-org/fafbseg-py/b62bed6572afb98ac6e64e738b8805341e7ee027/"


def select_ids():
    exp = Path("outputs/exp01")
    wanted = list(map(str, [*RIGHT_SUGAR_GRN_IDS, MN9]))
    runs = [exp / "baseline/v630_real.parquet"]
    runs.extend(exp / f"rate-check/v630_real_{rate}.parquet" for rate in (50, 150, 200))
    runs.extend(exp / f"baseline/v630_shuffled{i}.parquet" for i in (0, 1, 3, 2, 4))
    for path in runs:
        table = pq.read_table(path, columns=["flywire_id"])
        wanted.extend(
            sorted(set(map(str, np.unique(table.column(0).to_numpy()))) - set(wanted))
        )
    assert len(wanted) == 840
    ids = set(map(str, np.load("data/pack/v630/neuron_ids.npy"))) - set(wanted)
    with gzip.open(p / "classification.csv.gz", "rt") as f:
        rows = [
            (r["root_id"], r["super_class"], r["side"])
            for r in csv.DictReader(f)
            if r["root_id"] in ids
        ]
    rng = np.random.default_rng(630)
    chosen = []
    for name, num in (
        ("optic", 140),
        ("central", 64),
        ("visual_projection", 40),
        ("visual_centrifugal", 12),
    ):
        for hemi in ("left", "right"):
            population = sorted({i for i, c, h in rows if c == name and h == hemi})
            chosen.extend(rng.choice(population, num, replace=False))
    return wanted, chosen


def fetch(item):
    url, name = item
    target = p / name
    if not target.exists():
        for attempt in range(3):
            try:
                with urlopen(url, timeout=35) as resp:
                    data = resp.read()
                if target.suffix == ".skel":
                    n, m = struct.unpack_from("<II", data)
                    if not n or len(data) != 8 + n * 16 + m * 8:
                        raise ValueError(name)
                temp = target.with_name(target.name + ".tmp")
                temp.write_bytes(data)
                temp.replace(target)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    return f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {name}  {url}"


def main():
    (p / "mesh").mkdir(exist_ok=True, parents=True)
    codex = "https://storage.googleapis.com/flywire-data/codex/data/fafb/630/"
    skeletons = "https://flyem.mrc-lmb.cam.ac.uk/flyconnectome/flywire_skeletons_630/"
    core = [
        (codex + n + ".csv.gz", n + ".csv.gz")
        for n in ("coordinates", "classification", "neurons")
    ]
    core += [
        (BRAIN + "flybrains/meshes/FLYWIRE_whole_brain.ply", "brain.ply"),
        (REGIONS + "fafbseg/data/JFRC2NP.surf.fw.zip", "areas.zip"),
        (FLY + "flygym/data/mjcf/neuromechfly_seqik_kinorder_ypr.xml", "fly1.xml"),
        (FLY + "flygym/data/pose/pose_stretch.yaml", "pose.yaml"),
        (FLY + "LICENSE", "flygym-LICENSE"),
        (BRAIN + "LICENSE", "flybrains-LICENSE"),
        (REGIONS + "LICENSE", "fafbseg-LICENSE"),
    ]
    with ThreadPoolExecutor(6) as pool:
        manifest = list(pool.map(fetch, core))
        meshes = {
            Path(x.get("file")).name
            for x in ET.parse(p / "fly1.xml").findall(".//mesh")
        }
        wanted, extra = select_ids()
        for name, ids in (("wanted", wanted), ("background", extra)):
            (p / (name + ".txt")).write_text("\n".join(ids) + "\n")
        assets = [(FLY + "flygym/data/mesh/" + n, "mesh/" + n) for n in sorted(meshes)]
        assets += [(skeletons + i, i + ".skel") for i in wanted + extra]
        manifest.extend(pool.map(fetch, assets))
    (p / "sources.txt").write_text("\n".join(manifest) + "\n")
    print(
        f"{len(manifest)} source files, {len(wanted)} experimental and {len(extra)} context IDs."
    )


if __name__ == "__main__":
    main()
