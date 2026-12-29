"""DeCAL's lerobot_train.py with the Bench2Dex robot type registered (b2d_register.py).

  accelerate launch policy/DeCAL/train_b2d.py <lerobot_train args>   (see train.sh)

B2D_PROFILE=<first step>:<n steps> times those training steps (forward / backward / optimizer,
CUDA time per top-level module and per op, torch.profiler) and prints a [prof] report.
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_register  # noqa: E402,F401
from lerobot.scripts import lerobot_train  # noqa: E402

_gather_object = lerobot_train.gather_object


def gather_object(obj, accelerator):
    """Upstream always calls all_gather_object, which needs a process group: single-GPU runs have none."""
    if not torch.distributed.is_initialized():
        return [obj]
    return _gather_object(obj, accelerator)


lerobot_train.gather_object = gather_object


def _profiled(update_policy, first: int, count: int):
    """Wrap update_policy: steps [first, first + count) run under torch.profiler with synchronized
    phase timings; module forwards are labelled so the report attributes CUDA time to them."""
    from torch.profiler import ProfilerActivity, profile, record_function

    state = {"step": 0, "phases": [], "hooked": False}

    def hook_modules(model):
        model = getattr(model, "module", model)
        names = {"model." + n: m for n, m in model.model.named_children()}
        names.update({"qwen." + n: m for n, m in model.model.qwen3_vl_with_expert.named_children()})
        und = model.model.qwen3_vl_with_expert.und_expert
        names["und.visual"] = und.visual
        names["und.language_model"] = und.language_model
        for name, m in names.items():
            ctx = {}
            m.register_forward_pre_hook(lambda mod, inp, n=name, c=ctx: c.__setitem__(n, record_function("fwd/" + n).__enter__()))
            m.register_forward_hook(lambda mod, inp, out, n=name, c=ctx: c.pop(n).__exit__(None, None, None))

    def timed(fn, key, phase):
        def inner(*a, **k):
            torch.cuda.synchronize(); t = time.perf_counter()
            out = fn(*a, **k)
            torch.cuda.synchronize(); phase[key] = phase.get(key, 0.0) + time.perf_counter() - t
            return out
        return inner

    def wrapper(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, lr_scheduler=None, lock=None):
        state["step"] += 1
        if not first <= state["step"] < first + count:
            return update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, lr_scheduler, lock)
        if not state["hooked"]:
            hook_modules(policy); state["hooked"] = True
        phase = {}
        fwd, bwd, opt = policy.forward, accelerator.backward, optimizer.step
        policy.forward = timed(fwd, "forward", phase)
        accelerator.backward = timed(bwd, "backward", phase)
        optimizer.step = timed(opt, "optimizer", phase)
        torch.cuda.synchronize(); t = time.perf_counter()
        try:
            if state["step"] == first + count - 1:  # last profiled step: also the op-level trace
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    out = update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, lr_scheduler, lock)
                    torch.cuda.synchronize()
            else:
                out = update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, lr_scheduler, lock)
                torch.cuda.synchronize()
        finally:
            del policy.forward, accelerator.backward, optimizer.step
        phase["total"] = time.perf_counter() - t
        state["phases"].append(phase)
        print(f"[prof] step {state['step']}: " + " ".join(f"{k} {v:.3f}s" for k, v in phase.items()), flush=True)
        if state["step"] == first + count - 1:
            avg = {k: sum(p[k] for p in state["phases"]) / len(state["phases"]) for k in phase}
            print("[prof] mean " + " ".join(f"{k} {v:.3f}s" for k, v in avg.items()), flush=True)
            ev = prof.key_averages()
            mods = sorted((e for e in ev if e.key.startswith("fwd/")), key=lambda e: -e.device_time_total)
            print("[prof] module forward (CPU wall / CUDA ms, profiled step):", flush=True)
            for e in mods:
                print(f"[prof]   {e.key:40s} cpu {e.cpu_time_total / 1e3:9.1f}  cuda {e.device_time_total / 1e3:9.1f}", flush=True)
            print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=30, max_name_column_width=70), flush=True)
            prof.export_chrome_trace(os.environ.get("B2D_PROFILE_TRACE", f"/tmp/decal_prof_{os.getpid()}.json"))
            print(f"[prof] parameters by dtype / trainable:", flush=True)
            by = {}
            for n, p_ in getattr(policy, "module", policy).named_parameters():
                k = (str(p_.dtype), p_.requires_grad, n.split(".")[1] if n.startswith("model.") else n.split(".")[0])
                by[k] = by.get(k, 0) + p_.numel()
            for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:20]:
                print(f"[prof]   {k}: {v / 1e6:.1f}M", flush=True)
        return out

    return wrapper


if os.environ.get("B2D_PROFILE"):
    _first, _count = (int(x) for x in os.environ["B2D_PROFILE"].split(":"))
    lerobot_train.update_policy = _profiled(lerobot_train.update_policy, _first, _count)

if __name__ == "__main__":
    lerobot_train.main()
