"""Reload a DeCAL Bench2Dex checkpoint the way deploy_policy.py does and check that every saved
tensor (LoRA adapters included) ends up in the model unchanged.

  python policy/DeCAL/check_ckpt.py <output_dir>/checkpoints/<step>/pretrained_model
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_register as reg  # noqa: E402

import torch  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.DeCAL import DeCALPolicy  # noqa: E402
from safetensors.torch import load_file  # noqa: E402


def main(ckpt: str) -> None:
    config = PreTrainedConfig.from_pretrained(ckpt)
    config.compile_model = False
    policy = DeCALPolicy.from_pretrained(config=config, pretrained_name_or_path=ckpt, local_files_only=True)
    saved = load_file(os.path.join(ckpt, "model.safetensors"))
    loaded = policy.state_dict()
    missing = sorted(set(saved) - set(loaded))
    # Tied weights (embed_tokens = lm_head) are stored once: skip keys sharing storage with a saved one.
    saved_ptrs = {loaded[k].data_ptr() for k in saved if k in loaded}
    extra = sorted(k for k in set(loaded) - set(saved) if loaded[k].data_ptr() not in saved_ptrs)
    differ = [k for k in saved if k in loaded and not torch.equal(saved[k].cpu(), loaded[k].cpu().to(saved[k].dtype))]
    n_lora = sum(1 for k in saved if "lora_" in k)
    print(f"[check] LORA={reg.LORA} no_tactile={reg.no_tactile(config)} saved={len(saved)} lora_tensors={n_lora}")
    print(f"[check] not in model={len(missing)} not in file={len(extra)} values differ={len(differ)}")
    for name, keys in (("not in model", missing), ("not in file", extra), ("differ", differ)):
        if keys:
            print(f"[check] {name}: {keys[:5]}")
    ok = not missing and not extra and not differ and (n_lora > 0) == bool(reg.LORA)
    print("[check] OK" if ok else "[check] FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1])
