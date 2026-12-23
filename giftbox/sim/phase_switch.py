"""Copy the simulation state between two models of the same gift-box scene that differ only in the lid
(phase 1: static lid slab; phase 2: flex lid). Joints are matched by name, flex-vertex slide joints by body name."""
import numpy as np
import mujoco


def _jmap(m1, m2):
    pairs = []
    for j2 in range(m2.njnt):
        b2 = m2.jnt_bodyid[j2]; bname = m2.body(b2).name; jname = m2.joint(j2).name
        if jname:
            j1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_JOINT, jname)
        else:
            b1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_BODY, bname)
            if b1 < 0:
                continue
            k = j2 - m2.body_jntadr[b2]                      # k-th joint of that body
            j1 = m1.body_jntadr[b1] + k if k < m1.body_jntnum[b1] else -1
        if j1 >= 0:
            assert m1.jnt_type[j1] == m2.jnt_type[j2], (jname, bname)
            pairs.append((j1, j2))
    return pairs


def transfer_state(m1, d1, m2, d2, zero_plastic_edges=None):
    nq = {0: 7, 1: 4, 2: 1, 3: 1}; nv = {0: 6, 1: 3, 2: 1, 3: 1}
    pairs = _jmap(m1, m2)
    for j1, j2 in pairs:
        t = int(m1.jnt_type[j1])
        a1, a2 = m1.jnt_qposadr[j1], m2.jnt_qposadr[j2]; d2.qpos[a2:a2 + nq[t]] = d1.qpos[a1:a1 + nq[t]]
        if t == 2:
            # slide joint of a body authored at a different position (flex vertex with another rest shape): keep the
            # world position, i.e. shift qpos by the difference in body position along the axis
            b1, b2 = m1.jnt_bodyid[j1], m2.jnt_bodyid[j2]
            dp = m1.body_pos[b1] - m2.body_pos[b2]
            if np.any(np.abs(dp) > 0):
                assert m1.body_parentid[b1] == 0 and m2.body_parentid[b2] == 0, "rebase only for world children"
                assert np.allclose(m1.body_quat[b1], [1, 0, 0, 0]) and np.allclose(m2.body_quat[b2], [1, 0, 0, 0])
                d2.qpos[a2] += float(np.dot(m2.jnt_axis[j2], dp))
        v1, v2 = m1.jnt_dofadr[j1], m2.jnt_dofadr[j2]; d2.qvel[v2:v2 + nv[t]] = d1.qvel[v1:v1 + nv[t]]
    for a in range(m2.nu):
        a1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_ACTUATOR, m2.actuator(a).name)
        if a1 >= 0:
            d2.ctrl[a] = d1.ctrl[a1]
            if m2.actuator_actadr[a] >= 0 and m1.actuator_actadr[a1] >= 0:
                d2.act[m2.actuator_actadr[a]] = d1.act[m1.actuator_actadr[a1]]
    for e in range(m2.neq):
        e1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_EQUALITY, m2.eq(e).name)
        if e1 >= 0:
            d2.eq_active[e] = d1.eq_active[e1]
    p1, p2 = np.asarray(d1.plastic), np.asarray(d2.plastic)
    assert p1.shape == p2.shape, f"plastic state differs {p1.shape} vs {p2.shape}"
    if p2.size:
        d2.plastic[:] = d1.plastic
        if zero_plastic_edges is not None:
            d2.plastic[np.asarray(zero_plastic_edges, int)] = 0.0
    d2.time = d1.time
    mujoco.mj_forward(m2, d2)
    return len(pairs)
