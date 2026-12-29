"""Register Bench2Dex (multi_iiwa7_with_sharpa) with DeCAL's lerobot fork without editing it.

Import this before lerobot builds datasets or policies (train_b2d.py / stats_b2d.py do).

  robot_type  b2d_iiwa7_sharpa
  state/action 58 = left arm 7 | right arm 7 | left hand 22 | right hand 22  (DeCAL's Ur5_Sharpa
               order with 7-DoF arms: run with --policy.arm_action_dim=14 --policy.max_*_dim=58)
  tactile     60 = (left, right) x (thumb..pinky) x (Fx Fy Fz Mx My Mz), raw simulated fingertip wrench
  images      cam_front = cam_stereo_left, cam_left_wrist, cam_right_wrist; 10 deform maps = TacMaps

Changes to DeCAL behaviour:
  * the image / tactile frame offsets [-15, 0, 15] assume 30 fps; at Bench2Dex's 20 fps they
    become [-10, 0, 10] (same 0.5 s; override with DECAL_B2D_FRAME_OFFSET),
  * the raw tactile camera images (tactile_raws) do not exist in simulation: the policy skips
    that reconstruction loss when they are absent (modeling_decal already accepts None),
  * a tactile-free (vision-only) variant, selected by the training config (see _NoTactileCtx),
  * optional LoRA fine-tuning of the three Qwen3 experts (DECAL_B2D_LORA, see LoRALinear).
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lerobot.policies.DeCAL import configuration_decal, modeling_decal, transform_decal
from lerobot.transforms import constants
from lerobot.transforms.utils import make_bool_mask
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE, OBS_STR, OBS_TACTILE_IMAGES

ROBOT_TYPE = "b2d_iiwa7_sharpa"
STATE_DIM = 58
ARM_DIM = 14
FPS = 20
FINGERS = [f"{side}_{finger}" for side in ("left", "right") for finger in ("thumb", "index", "middle", "ring", "pinky")]
CAMERAS = {  # LeRobot feature name -> Bench2Dex camera id
    "cam_front": "cam_stereo_left",
    "cam_left_wrist": "cam_wrist_left",
    "cam_right_wrist": "cam_wrist_right",
}
FRAME_OFFSET = int(os.environ.get("DECAL_B2D_FRAME_OFFSET", "10"))


def state_permutation(names: list[str]) -> np.ndarray:
    """Bench2Dex joint order -> left arm | right arm | left hand | right hand."""
    groups = [
        [i for i, n in enumerate(names) if n.startswith("A")],
        [i for i, n in enumerate(names) if n.startswith("multi_A")],
        [i for i, n in enumerate(names) if n.startswith("left_")],
        [i for i, n in enumerate(names) if n.startswith("multi_right_")],
    ]
    if [len(g) for g in groups] != [7, 7, 22, 22]:
        raise ValueError(f"unexpected joint groups {[len(g) for g in groups]}")
    return np.concatenate(groups)


constants.MASK_MAPPING[ROBOT_TYPE] = make_bool_mask(STATE_DIM)
constants.FEATURE_MAPPING[ROBOT_TYPE] = {OBS_STATE: ["observation.state"], ACTION: ["action"]}
constants.IMAGE_MAPPING[ROBOT_TYPE] = {
    "observation.images.cam_front": f"{OBS_IMAGES}.image0",
    "observation.images.cam_left_wrist": f"{OBS_IMAGES}.image1",
    "observation.images.cam_right_wrist": f"{OBS_IMAGES}.image2",
    **{f"observation.tactile_deforms.{f}_deform": f"{OBS_TACTILE_IMAGES}.{f}_deform" for f in FINGERS},
}

# The dataset transforms are built from the class-level dims when the config is instantiated.
configuration_decal.DeCALDatasetConfig.max_state_dim = STATE_DIM
configuration_decal.DeCALDatasetConfig.max_action_dim = STATE_DIM
configuration_decal.DeCALConfig.image_delta_indices = property(lambda self: [-FRAME_OFFSET, 0, FRAME_OFFSET])

_raw = modeling_decal.DeCALPolicy._preprocess_tactile_raw


def _preprocess_tactile_raw(self, batch):
    if f"{OBS_TACTILE_IMAGES}.{FINGERS[0]}_raw" not in batch:
        return None
    return _raw(self, batch)


modeling_decal.DeCALPolicy._preprocess_tactile_raw = _preprocess_tactile_raw

# The deform-map optical flow goes through numpy, which has no bfloat16: the bf16 inference batch
# (deploy_policy.py) would fail there, while training feeds float32 frames.
_flow = modeling_decal.compute_tactile_flow


def _compute_tactile_flow(tactile_images, *args, **kwargs):
    return _flow(tactile_images.float(), *args, **kwargs)


modeling_decal.compute_tactile_flow = _compute_tactile_flow

# UnifyDeCALInputsTransformFn keeps a fixed key list that includes the raw tactile images; keep
# the same list but let the raw ones be absent.
_UNIFY_KEYS = (
    [OBS_STATE, ACTION, f"{OBS_STR}.tactile"]
    + [f"{OBS_IMAGES}.image{i}{s}" for s in ("", "_mask") for i in range(3)]
    + [f"{OBS_TACTILE_IMAGES}.{f}_deform{s}" for s in ("", "_mask") for f in FINGERS]
    + [f"{OBS_STR}.{k}" for k in ("pixel_values", "image_grid_thw", "input_ids", "attention_mask")]
)
_UNIFY_OPTIONAL = [f"{OBS_TACTILE_IMAGES}.{f}_raw{s}" for s in ("", "_mask") for f in FINGERS]


def _unify(self, data):
    out = {k: data[k] for k in _UNIFY_KEYS}
    out.update({k: data[k] for k in _UNIFY_OPTIONAL if k in data})
    return out


transform_decal.UnifyDeCALInputsTransformFn.__call__ = _unify


# Vision-only baseline.  --policy.use_tactile_gen_branch=false alone does not remove tactile: the
# MultiFingerTactileEncoder still feeds per-layer cross-attention.  A config with the gen branch,
# the gate and the encoder-deform loss all off is treated as tactile-free: the cross-attention
# layers add nothing to the residual stream and the tactile encoder is frozen (its output is unused).
#   --policy.use_tactile_gen_branch=false --policy.use_tactile_gate=false
#   --policy.use_tactile_force=false --policy.lambda_tactile_encoder_deform=0
class _NoTactileCtx(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)  # callers read its dtype

    def forward(self, query, key, value):
        return torch.zeros_like(query), None


def no_tactile(config) -> bool:
    return (not config.use_tactile_gen_branch and not config.use_tactile_gate
            and config.lambda_tactile_encoder_deform == 0)


_model_init = modeling_decal.DeCALModel.__init__


def _init_model(self, config):
    _model_init(self, config)
    if no_tactile(config):
        expert = self.qwen3_vl_with_expert
        expert.tactile_cross_attn_layers = nn.ModuleList(_NoTactileCtx() for _ in expert.tactile_cross_attn_layers)
        self.tactile_encoder.requires_grad_(False)
        self.tactile_encoder_deform_decoder.requires_grad_(False)
        print("[b2d] tactile-free DeCAL: tactile cross-attention disabled, tactile encoder frozen", flush=True)
    if LORA:
        _add_lora(self, LORA)


modeling_decal.DeCALModel.__init__ = _init_model


# LoRA fine-tuning (not in upstream DeCAL).  DECAL_B2D_LORA="und=16/gen=16/act=32" freezes the three
# Qwen3 experts (und incl. its vision tower, gen, act) and adds rank-r adapters (alpha = 2 r) to the
# attention and MLP projections of their decoder layers.  Everything outside the experts that is not
# already frozen (state / action / time projections, Cosmos projections, tactile modules of a tactile
# run) is still trained in full.  The ranks are saved as b2d_lora.json next to each checkpoint and
# read back by from_pretrained, so deploy rebuilds the same adapters.
LORA_FILE = "b2d_lora.json"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _parse_lora(spec: str) -> dict[str, int]:
    parts = spec.replace("/", ",").split(",")
    out = {k.strip(): int(v) for k, v in (p.split("=") for p in parts if p.strip())}
    if not set(out) <= {"und", "gen", "act"}:
        raise ValueError(f"DECAL_B2D_LORA keys must be und / gen / act, got {spec!r}")
    return {k: r for k, r in out.items() if r > 0}


LORA = _parse_lora(os.environ.get("DECAL_B2D_LORA", ""))


class LoRALinear(nn.Linear):
    """nn.Linear with a frozen base and a trainable low-rank update.  The base keeps the `weight` /
    `bias` state-dict keys, so pretrained checkpoints load into it unchanged."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight.requires_grad_(False)
        self.bias = base.bias.requires_grad_(False) if base.bias is not None else None
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=self.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=self.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.scale = alpha / rank

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        update = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return out + (update * self.scale).to(out.dtype)


def _add_lora(model, ranks: dict[str, int]) -> None:
    expert = model.qwen3_vl_with_expert
    stacks = {"und": expert.und_expert, "gen": expert.gen_expert, "act": expert.act_expert}
    layers = {"und": expert.und_expert.language_model.layers, "gen": expert.gen_expert.layers,
              "act": expert.act_expert.layers}
    for name, stack in stacks.items():
        stack.requires_grad_(False)
    for name, rank in ranks.items():
        for layer in layers[name]:
            for parent in (layer.self_attn, layer.mlp):
                for target in LORA_TARGETS:
                    if isinstance(getattr(parent, target, None), nn.Linear):
                        setattr(parent, target, LoRALinear(getattr(parent, target), rank, 2.0 * rank))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[b2d] LoRA {ranks}: {n_lora / 1e6:.1f}M adapter params; trainable {n_train / 1e6:.1f}M of "
          f"{n_all / 1e6:.0f}M", flush=True)


_save_policy = modeling_decal.DeCALPolicy._save_pretrained
_from_pretrained = modeling_decal.DeCALPolicy.from_pretrained.__func__


def _save_pretrained(self, save_directory):
    _save_policy(self, save_directory)
    if LORA:
        with open(os.path.join(save_directory, LORA_FILE), "w") as f:
            json.dump(LORA, f)


def _load_pretrained(cls, pretrained_name_or_path, *args, **kwargs):
    global LORA
    spec = os.path.join(str(pretrained_name_or_path), LORA_FILE)
    if os.path.isfile(spec):  # a LoRA checkpoint; the InternVLA init checkpoint has none
        with open(spec) as f:
            LORA = {k: int(v) for k, v in json.load(f).items()}
    return _from_pretrained(cls, pretrained_name_or_path, *args, **kwargs)


modeling_decal.DeCALPolicy._save_pretrained = _save_pretrained
modeling_decal.DeCALPolicy.from_pretrained = classmethod(_load_pretrained)


# Optional TacCorrupt fault augmentation of the tactile inputs (DECAL_B2D_TAC_AUG, see tac_aug.py).
# Placed last so its checkpoint hook wraps the LoRA one.
import tac_aug  # noqa: E402

TAC_AUG = tac_aug.install(FINGERS)
