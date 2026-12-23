"""Replay recording for offline rendering (render/blender_replay.py).

Records what the simulation cameras could see: the visible geometry of each model the episode uses (the tied box, the
untied twin, the flip model), and, at a fixed frame rate, every body pose, every flex vertex and every camera pose.
Read-only: nothing here changes the simulation state, so a recorded episode runs exactly as an unrecorded one.

Enable it with gyre-ribbon run's environment variable REPLAY=<path.npz> (REPLAY_FPS, default 30). The file is written when
the episode ends, including after an exception or a stall.
"""
import numpy as np
import mujoco

VISIBLE_GROUPS = (0, 1, 2)          # MuJoCo's default visible geom groups: what the rendered cameras show
G = mujoco.mjtGeom


def _box():
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    return v, np.array(f)


def _sphere(nu=32, nv=16):
    th = np.linspace(0, np.pi, nv + 1); ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = [[0, 0, 1]] + [[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in th[1:-1] for p in ph] + [[0, 0, -1]]
    f = [(0, 1 + i, 1 + (i + 1) % nu) for i in range(nu)]
    for r in range(nv - 2):
        a, b = 1 + r * nu, 1 + (r + 1) * nu
        for i in range(nu):
            j = (i + 1) % nu
            f += [(a + i, b + i, b + j), (a + i, b + j, a + j)]
    last = len(v) - 1; a = 1 + (nv - 2) * nu
    f += [(a + i, last, a + (i + 1) % nu) for i in range(nu)]
    return np.array(v, float), np.array(f)


def _cylinder(r, h, nu=32, caps=True):
    ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    ring = np.c_[r * np.cos(ph), r * np.sin(ph)]
    v = np.vstack([np.c_[ring, np.full(nu, -h)], np.c_[ring, np.full(nu, h)]])
    f = []
    for i in range(nu):
        j = (i + 1) % nu
        f += [(i, j, nu + j), (i, nu + j, nu + i)]
    if caps:
        v = np.vstack([v, [[0, 0, -h], [0, 0, h]]]); c0, c1 = 2 * nu, 2 * nu + 1
        f += [(c0, (i + 1) % nu, i) for i in range(nu)] + [(c1, nu + i, nu + (i + 1) % nu) for i in range(nu)]
    return v, np.array(f)


def _capsule(r, h, nu=32, nv=16):
    v, f = _sphere(nu, nv)
    v = v * r; v[:, 2] += np.where(v[:, 2] >= 0, h, -h)       # split the sphere at the equator, push the halves apart
    return v, f


def primitive_mesh(gtype, size):
    """Triangle mesh (vertices in the geom frame, faces) of a primitive geom; None for types not rendered here."""
    s = np.asarray(size, float)
    if gtype == G.mjGEOM_BOX:
        v, f = _box(); return v * s, f
    if gtype == G.mjGEOM_SPHERE:
        v, f = _sphere(); return v * s[0], f
    if gtype == G.mjGEOM_ELLIPSOID:
        v, f = _sphere(); return v * s, f
    if gtype == G.mjGEOM_CYLINDER:
        return _cylinder(s[0], s[1])
    if gtype == G.mjGEOM_CAPSULE:
        return _capsule(s[0], s[1])
    if gtype == G.mjGEOM_PLANE:
        hx, hy = (s[0] or 2.0), (s[1] or 2.0)
        return np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], float), np.array([(0, 1, 2), (0, 2, 3)])
    return None


def model_geometry(m):
    """The visible geometry of a model: per geom its body, local pose, colour and triangle mesh; per flex its surface
    triangles. Concatenated arrays with per-item offsets (np.savez friendly)."""
    names = lambda adr, i: mujoco.mj_id2name(m, adr, i) or ""
    geoms, V, F = [], [], []
    nv = nf = 0
    for g in range(m.ngeom):
        if m.geom_group[g] not in VISIBLE_GROUPS:
            continue
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        if rgba[3] <= 0:
            continue
        t = m.geom_type[g]
        if t == G.mjGEOM_MESH:
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        else:
            vf = primitive_mesh(t, m.geom_size[g])
            if vf is None:
                continue
            v, f = vf
        geoms.append((g, m.geom_bodyid[g], len(v), len(f), nv, nf, rgba))
        V.append(np.asarray(v, np.float32)); F.append(np.asarray(f, np.int32)); nv += len(v); nf += len(f)
    gi = np.array([x[0] for x in geoms], int)
    out = dict(
        geom_id=gi, geom_name=np.array([names(mujoco.mjtObj.mjOBJ_GEOM, g) for g in gi]),
        geom_body=np.array([x[1] for x in geoms], int), geom_vnum=np.array([x[2] for x in geoms], int),
        geom_fnum=np.array([x[3] for x in geoms], int), geom_vadr=np.array([x[4] for x in geoms], int),
        geom_fadr=np.array([x[5] for x in geoms], int), geom_rgba=np.array([x[6] for x in geoms], np.float32).reshape(-1, 4),
        geom_pos=m.geom_pos[gi].astype(np.float32), geom_quat=m.geom_quat[gi].astype(np.float32),
        geom_type=m.geom_type[gi].astype(int), geom_matname=np.array([names(mujoco.mjtObj.mjOBJ_MATERIAL, m.geom_matid[g])
                                                                      if m.geom_matid[g] >= 0 else "" for g in gi]),
        vert=np.concatenate(V) if V else np.zeros((0, 3), np.float32), face=np.concatenate(F) if F else np.zeros((0, 3), np.int32),
        body_name=np.array([names(mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]),
        cam_name=np.array([names(mujoco.mjtObj.mjOBJ_CAMERA, c) for c in range(m.ncam)]),
        cam_fovy=m.cam_fovy.astype(np.float32).copy())
    # flexes: surface triangles in the flex's own vertex numbering (2-D: its elements; 3-D: tetrahedron faces used once)
    FV, FF, fl = [], [], []
    nfv = 0
    for f in range(m.nflex):
        dim = int(m.flex_dim[f]); n = int(m.flex_elemnum[f])
        el = m.flex_elem[m.flex_elemdataadr[f]:m.flex_elemdataadr[f] + n * (dim + 1)].reshape(n, dim + 1)
        if dim == 2:
            tri = el
        elif dim == 3:
            faces = np.vstack([el[:, [0, 2, 1]], el[:, [0, 1, 3]], el[:, [0, 3, 2]], el[:, [1, 2, 3]]])
            key = np.sort(faces, axis=1)
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            tri = faces[cnt[inv.ravel()] == 1]
        else:
            continue
        fl.append((f, int(m.flex_vertadr[f]), int(m.flex_vertnum[f]), nfv, len(tri), float(m.flex_radius[f]),
                   m.flex_rgba[f] if m.flex_matid[f] < 0 else m.mat_rgba[m.flex_matid[f]],
                   names(mujoco.mjtObj.mjOBJ_FLEX, f)))
        FF.append(np.asarray(tri, np.int32)); nfv += len(tri)
    out.update(flex_id=np.array([x[0] for x in fl], int), flex_vertadr=np.array([x[1] for x in fl], int),
               flex_vertnum=np.array([x[2] for x in fl], int), flex_fadr=np.array([x[3] for x in fl], int),
               flex_fnum=np.array([x[4] for x in fl], int), flex_radius=np.array([x[5] for x in fl], np.float32),
               flex_rgba=np.array([x[6] for x in fl], np.float32).reshape(-1, 4), flex_name=np.array([x[7] for x in fl]),
               flex_face=np.concatenate(FF) if FF else np.zeros((0, 3), np.int32))
    return out


class ReplayRecorder:
    """Call step(m, d) every simulation step; save() writes one npz: per model k the geometry (m{k}_*) and the frames
    recorded while that model was live (m{k}_t, m{k}_xpos, m{k}_xquat, m{k}_flexvert, m{k}_cam_xpos, m{k}_cam_xmat)."""

    def __init__(self, path, fps=30.0, meta=None):
        self.path, self.dt = str(path), 1.0 / float(fps)
        self.meta = meta or {}                # json-able: the scene parameters (FP), e.g. where the table props stand
        self.next_t = 0.0
        self.models = []                    # MjModel objects, in order of first use
        self.frames = []                    # (k, t, xpos, xquat, flexvert, cam_xpos, cam_xmat)

    def step(self, m, d):
        t = float(d.time)
        if t + 1e-9 < self.next_t:
            return
        self.next_t = (np.floor(t / self.dt + 1e-6) + 1) * self.dt
        k = next((i for i, mm in enumerate(self.models) if mm is m), None)
        if k is None:
            self.models.append(m); k = len(self.models) - 1
        self.frames.append((k, t, d.xpos.astype(np.float32), d.xquat.astype(np.float32),
                            np.asarray(d.flexvert_xpos, np.float32).copy(), d.cam_xpos.astype(np.float32),
                            d.cam_xmat.astype(np.float32)))

    def save(self):
        import json
        out = dict(fps=np.float32(1.0 / self.dt), n_models=len(self.models), meta_json=np.array(json.dumps(self.meta, default=str)),
                   order=np.array([fr[0] for fr in self.frames], int), t=np.array([fr[1] for fr in self.frames], np.float32))
        for k, m in enumerate(self.models):
            for key, v in model_geometry(m).items():
                out[f"m{k}_{key}"] = v
            fr = [x for x in self.frames if x[0] == k]
            out[f"m{k}_t"] = np.array([x[1] for x in fr], np.float32)
            for j, key in enumerate(("xpos", "xquat", "flexvert", "cam_xpos", "cam_xmat"), start=2):
                out[f"m{k}_{key}"] = np.stack([x[j] for x in fr]) if fr else np.zeros((0,))
        np.savez_compressed(self.path, **out)
        return self.path
