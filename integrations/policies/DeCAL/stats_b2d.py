"""DeCAL's util_scripts/compute_norm_stats_single.py with the Bench2Dex robot type registered.

  python policy/DeCAL/stats_b2d.py --decal-root <DeCAL clone> --action_mode abs --chunk_size 50 \
      --repo_id b2d/t26_replay      (writes ${HF_LEROBOT_HOME}/stats/abs/<repo_id>/stats.json)
"""

import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
root = os.environ.get("DECAL_ROOT", "DeCAL")
if "--decal-root" in sys.argv:
    i = sys.argv.index("--decal-root")
    root = sys.argv[i + 1]
    del sys.argv[i:i + 2]
import b2d_register  # noqa: E402,F401

runpy.run_path(os.path.join(root, "util_scripts", "compute_norm_stats_single.py"), run_name="__main__")
