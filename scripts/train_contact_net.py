"""Train TVCG's contact net for one task from clean demonstration replays and export the weights (.npz).

Inputs are replays recorded by ``integrations/policies/TRex/f6_sim/replay_f6.py`` (one npz per episode with joint
``torque``, ``qpos`` and the fingertip contact records). The net never sees the tactile signal or a policy.

* Features, per pad: the torques and angles of that finger's joints, their changes over 1 and 3 steps, and a one-hot
  pad id (zero-padded to the longest finger).
* Contact net: MLP (128-128, SiLU) -> P(contact), contact = |summed normal force| > 0.708 N; BCE with positive
  weighting, 4000 Adam steps (lr 1e-3, batch 4096).
* Wrench net: same MLP -> F6 (scaled by the std over contact frames), smooth-L1, 6000 steps, cosine schedule.
* Train/test split by base episode (``episode_N`` and its replay twin ``episode_N_1`` stay on the same side).

    python scripts/train_contact_net.py <replay npz dir> <out.npz> [--n-test 10]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from taccorrupt.f6 import normal_magnitude, wrench_body  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CONTACT_LABEL_N, CONTACT_F6_N, LAGS = 0.708, 1.34, (1, 3)
PADS = ["L_th", "L_ix", "L_mi", "L_ri", "L_pi", "R_th", "R_ix", "R_mi", "R_ri", "R_pi"]

ap = argparse.ArgumentParser()
ap.add_argument("replay_dir")
ap.add_argument("out")
ap.add_argument("--n-test", type=int, default=10, help="held-out base episodes")
ap.add_argument("--joint-map", default=os.path.join(ROOT, "assets", "joint_map_54to58.npy"),
                help="index of each observation joint (54 active DOFs) in the replay's 58-joint order")
a = ap.parse_args()
torch.set_num_threads(8)
torch.manual_seed(0)
rng = np.random.default_rng(0)

files = sorted(glob.glob(os.path.join(a.replay_dir, "*.npz")))
d0 = np.load(files[0], allow_pickle=True)
joint_names = [str(x) for x in d0["joint_names"]]
fingers = [str(t).replace("_elastomer", "") for t in d0["tip_bodies"]]
jidx = [[k for k, n in enumerate(joint_names) if n.startswith(f + "_")] for f in fingers]
NJ = max(len(j) for j in jidx)


def feats(tq, q):
    out = []
    for i, j in enumerate(jidx):
        x = [tq[:, j], q[:, j]]
        for h in LAGS:
            x += [tq[:, j] - np.roll(tq[:, j], h, 0), q[:, j] - np.roll(q[:, j], h, 0)]
        x = np.concatenate(x, 1)
        x = np.pad(x, ((0, 0), (0, 6 * NJ - x.shape[1])))
        out.append(np.concatenate([x, np.tile(np.eye(10)[i], (len(x), 1))], 1))
    return np.stack(out, 1).astype(np.float32)          # [T, 10, D]


E = []
for f in files:
    d = np.load(f, allow_pickle=True)
    f6 = wrench_body(d["normal_w"], d["friction_w"], d["point_w"], d["body_pos_w"], d["body_quat_w"]).astype(np.float32)
    E.append(dict(base=re.sub(r"_1$", "", os.path.basename(f)[:-4]), X=feats(d["torque"], d["qpos"]),
                  y=normal_magnitude(d["normal_w"]) > CONTACT_LABEL_N, f6=f6))
bases = sorted({e["base"] for e in E})
test = set(rng.permutation(bases)[: a.n_test].tolist())
first = {}
for e in E:
    first.setdefault(e["base"], e)
tr = [e for e in E if e["base"] not in test]
ts = [first[b] for b in sorted(test)]                    # one replay per held-out episode
print(f"{len(files)} files, {len(bases)} base episodes; train {len(tr)} files, test {len(ts)} episodes")
X = np.concatenate([e["X"].reshape(-1, e["X"].shape[-1]) for e in tr])
mu, sd = X.mean(0), X.std(0) + 1e-6
sd[-10:], mu[-10:] = 1, 0                                 # leave the one-hot pad id unnormalised
Xt = torch.tensor((X - mu) / sd)


def mlp(nout):
    return torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.SiLU(), torch.nn.Linear(128, 128),
                               torch.nn.SiLU(), torch.nn.Linear(128, nout))


# contact net
Y = np.concatenate([e["y"].reshape(-1) for e in tr])
Yt = torch.tensor(Y, dtype=torch.float32)
cnet = mlp(1)
opt = torch.optim.Adam(cnet.parameters(), 1e-3)
pw = torch.tensor((1 - Y.mean()) / Y.mean())
for it in range(4000):
    b = torch.randint(0, len(Xt), (4096,))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(cnet(Xt[b])[:, 0], Yt[b], pos_weight=pw)
    opt.zero_grad()
    loss.backward()
    opt.step()
# wrench net
F = np.concatenate([e["f6"].reshape(-1, 6) for e in tr])
ysd = F[np.linalg.norm(F[:, :3], axis=1) > CONTACT_F6_N].std(0) + 1e-6
fnet = mlp(6)
opt = torch.optim.Adam(fnet.parameters(), 1e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
Ft = torch.tensor(F / ysd)
for it in range(6000):
    b = torch.randint(0, len(Xt), (4096,))
    loss = torch.nn.functional.smooth_l1_loss(fnet(Xt[b]), Ft[b])
    opt.zero_grad()
    loss.backward()
    opt.step()
    sch.step()
Fp = np.concatenate([e["f6"] for e in tr])
TPL = np.zeros((10, 6), np.float32)                       # median contact wrench per pad (TacMap substitute scale)
for i in range(10):
    c = np.linalg.norm(Fp[:, i, :3], axis=1) > CONTACT_F6_N
    if c.any():
        TPL[i] = np.median(Fp[c, i], 0)


def auroc(s, y):
    y = y.astype(bool)
    if y.all() or (~y).all():
        return np.nan
    r = np.argsort(np.argsort(s))
    return (r[y].mean() - (y.sum() - 1) / 2) / (~y).sum()


with torch.no_grad():
    P = np.concatenate([torch.sigmoid(cnet(torch.tensor((e["X"] - mu) / sd))[..., 0]).numpy() for e in ts])
    Fh = np.concatenate([fnet(torch.tensor((e["X"] - mu) / sd)).numpy() * ysd for e in ts])
Yte, Fte = np.concatenate([e["y"] for e in ts]), np.concatenate([e["f6"] for e in ts])
print("held-out contact AUROC (pooled) %.3f" % auroc(P.ravel(), Yte.ravel()))
for i in range(10):
    c = np.linalg.norm(Fte[:, i, :3], axis=1) > CONTACT_F6_N
    rel = (np.median(np.abs(np.linalg.norm(Fh[c, i, :3], axis=1) - np.linalg.norm(Fte[c, i, :3], axis=1))
                     / np.linalg.norm(Fte[c, i, :3], axis=1)) if c.sum() > 20 else np.nan)
    print(f"  {PADS[i]}: contact {Yte[:, i].mean():.3f}  AUROC {auroc(P[:, i], Yte[:, i]):.3f}  "
          f"median |F| rel. error {rel:.2f}")

W = {"jidx_flat": np.array(sum(jidx, [])), "jidx_len": np.array([len(j) for j in jidx]), "NJ": np.array(NJ),
     "map54to58": np.load(a.joint_map), "f6_ysd": ysd.astype(np.float32), "f6_tpl": TPL,
     "c_mu": mu.astype(np.float32), "c_sd": sd.astype(np.float32), "f_mu": mu.astype(np.float32),
     "f_sd": sd.astype(np.float32)}
for tag, net in (("c", cnet), ("f", fnet)):
    for k, v in net.state_dict().items():
        W[f"{tag}_{k.replace('.', '_')}"] = v.numpy().astype(np.float32)
np.savez(a.out, **W)
print("saved", a.out)
