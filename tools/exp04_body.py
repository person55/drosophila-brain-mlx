"""NeuroMechFly physics for EXP-04. No MLX dependency, including on replay hosts."""

from __future__ import annotations

import numpy as np
from flygym import Fly
from flygym.arena import FlatTerrain
from flygym.examples.locomotion import HybridTurningController
from flygym.preprogrammed import default_leg_sensor_placements
from scipy.spatial.transform import Rotation

LEGS = ("LF", "LM", "LH", "RF", "RM", "RH")
STEP = 0.0001
TICKS = 50
PATCH = (5.0, 0.0, 2.0)


class Body:
    def __init__(self, seed):
        fly = Fly(
            name="Fly",
            enable_adhesion=True,
            contact_sensor_placements=default_leg_sensor_placements,
        )
        arena = FlatTerrain(size=(20, 12))
        for i, (x, y, a, b) in enumerate(
            [
                (-20.1, 0, 0.1, 12),
                (20.1, 0, 0.1, 12),
                (0, -12.1, 20.2, 0.1),
                (0, 12.1, 20.2, 0.1),
            ]
        ):
            arena.root_element.worldbody.add(
                "geom", name=f"wall{i}", type="box", pos=(x, y, 2), size=(a, b, 2)
            )
        self.sim = HybridTurningController(
            fly=fly, cameras=[], timestep=STEP, seed=seed, arena=arena
        )
        self.obs, _ = self.sim.reset(seed=seed)
        self.model = m = self.sim.physics.model
        self.data = self.sim.physics.data
        self.ground = m.name2id("ground", "geom")
        self.feet = {
            m.name2id(f"Fly/{leg}Tarsus5", "geom"): i for i, leg in enumerate(LEGS)
        }
        self.geoms = np.flatnonzero(m.geom_dataid >= 0)
        self.names = [m.id2name(int(i), "geom").split("/")[-1] for i in self.geoms]
        if len(self.names) != 69 or len(self.feet) != 6:
            raise ValueError("Unexpected FlyGym morphology")

    def step(self, drive):
        command = np.full(2, drive, dtype=np.float64)
        for _ in range(TICKS):
            self.obs, _, done, truncated, _ = self.sim.step(command)
            if done or truncated:
                raise RuntimeError("Unexpected episode end")
        if not np.all(np.isfinite(self.data.qpos)):
            raise ValueError("Nonfinite joint state")

    def sample(self):
        d = self.data
        contact = np.zeros(6, np.uint8)
        for c in d.contact:
            a, b = c.geom1, c.geom2
            other = b if a == self.ground else a if b == self.ground else None
            if other in self.feet and c.efc_address >= 0:
                contact[self.feet[other]] = 1
        # Read all pose components at one MuJoCo observation boundary.
        pos = d.geom_xpos[self.geoms]
        rot = Rotation.from_matrix(d.geom_xmat[self.geoms].reshape(-1, 3, 3)).as_quat()
        return {
            "xyz": self.obs["fly"][0].copy(),
            "feet": self.obs["end_effectors"].copy(),
            "contact": contact,
            "pose": np.column_stack((pos, rot)).ravel(),
            "joints": self.obs["joints"][0].copy(),
        }

    def meshes(self):
        """Local compiled MuJoCo mesh coordinates, with display-only decimation."""
        import trimesh

        m = self.model
        meshes = []
        for name, i in zip(self.names, self.geoms, strict=True):
            j = m.geom_dataid[i]
            p, q = m.mesh_vertadr[j], m.mesh_faceadr[j]
            mesh = trimesh.Trimesh(
                m.mesh_vert[p : p + m.mesh_vertnum[j]].copy(),
                m.mesh_face[q : q + m.mesh_facenum[j]].copy(),
                process=False,
            )
            if len(mesh.faces) > 300:
                mesh = mesh.simplify_quadric_decimation(
                    face_count=max(220, len(mesh.faces) // 6)
                )
            if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                raise ValueError(f"Invalid mesh for {name}")
            meshes.append(
                {
                    "name": name,
                    "vertices": np.round(mesh.vertices.ravel(), 6).tolist(),
                    "indices": mesh.faces.ravel().tolist(),
                }
            )
        return meshes

    def close(self):
        self.sim.close()
