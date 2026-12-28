"""G1 + tasima kutusu: onden/yandan goruntu ve teknik ozellikler.
Kullanim: MUJOCO_GL=egl python -I scripts/robot_views.py"""
import mujoco
import numpy as np
from carrygen import payload

spec = payload.g1_with_box_spec()
spec.visual.rgba.haze = [1, 1, 1, 1]
spec.visual.global_.offwidth = 1400
spec.visual.global_.offheight = 1400
m = spec.compile()
d = mujoco.MjData(m)
# varsayilan durus; govdeyi yerden yukseltip ayaklari zemine oturt
import re
from mjlab.asset_zoo.robots import get_g1_robot_cfg
init = get_g1_robot_cfg().init_state
d.qpos[:3] = init.pos  # serbest eklem: konum
d.qpos[3:7] = [1, 0, 0, 0]
for pat, val in init.joint_pos.items():
  for j in range(m.njnt):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    if n and re.fullmatch(pat.replace("robot/", ""), n.split("/")[-1]):
      d.qpos[m.jnt_qposadr[j]] = val
mujoco.mj_forward(m, d)
zmin = min(d.geom_xpos[i, 2] - m.geom_rbound[i] * 0 for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i])
mujoco.mj_forward(m, d)

# ---- ozellikler ----
names = lambda t, n: [mujoco.mj_id2name(m, t, i) for i in range(n)]
masses = m.body_mass
robot_mass = float(masses.sum())
hinge = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
print("toplam govde sayisi:", m.nbody)
print("menteseli eklem (serbestlik derecesi):", len(hinge), " eyleyici:", m.nu)
print(f"toplam kutle (kutu bos): {robot_mass:.2f} kg")
pts = np.array([d.geom_xpos[i] for i in range(m.ngeom) if m.geom_group[i] in (0, 1) or m.geom_contype[i]])
print("govde gruplari: ", sorted(set(int(g) for g in m.geom_group)))
for grp in (0, 1, 2, 3):
  idx = [i for i in range(m.ngeom) if m.geom_group[i] == grp]
  if idx:
    z = d.geom_xpos[idx, 2]
    print(f"grup {grp}: {len(idx)} geom, z araligi {z.min():.2f} .. {z.max():.2f}")
leg = [n for n in names(mujoco.mjtObj.mjOBJ_JOINT, m.njnt) if n and ("hip" in n or "knee" in n or "ankle" in n)]
arm = [n for n in names(mujoco.mjtObj.mjOBJ_JOINT, m.njnt) if n and ("shoulder" in n or "elbow" in n or "wrist" in n)]
waist = [n for n in names(mujoco.mjtObj.mjOBJ_JOINT, m.njnt) if n and "waist" in n]
print("bacak eklemi:", len(leg), " kol eklemi:", len(arm), " bel eklemi:", len(waist))
bx, by, bz = payload.BOX_SIZE
print("kutu boyutu (m):", payload.BOX_SIZE, " govdeye gore konum:", payload.BOX_POS)

# ---- goruntu ----
opt = mujoco.MjvOption()
for g in range(6):
  opt.geomgroup[g] = 1
r = mujoco.Renderer(m, 900, 700)
for ad, az, el, name in [("on", 180, -5, "on"), ("yan", 90, -5, "yan"), ("ucuncu", 150, -15, "uc_boyut")]:
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [d.qpos[0], d.qpos[1], d.qpos[2] * 0.85]
  cam.distance = 2.6
  cam.azimuth = az
  cam.elevation = el
  r.update_scene(d, cam, opt)
  img = r.render()
  import PIL.Image as I
  bg = (img.sum(axis=2) == 0)  # saf siyah arka plani beyaza cevir
  img = img.copy()
  img[bg] = 255
  I.fromarray(img).save(f"results/gorsel/g1_{name}.png")
  print("yazildi:", f"results/gorsel/g1_{name}.png")
