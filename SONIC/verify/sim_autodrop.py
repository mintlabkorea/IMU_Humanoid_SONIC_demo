"""run_sim_loop.py wrapper for unattended verification.

Once the flag file given by SONIC_DROP_FLAG appears, sets the robot down like an operator
pressing `7` `7` `9` in the viewer: lower the elastic band twice by 0.1 m, then release it.
Releasing at hanging height drops the robot about 17 cm and it fell in 2 of 6 runs; lowered
first, 0 of 6 (2026-12-17). Everything else is upstream code.
"""
import os
import threading
import time

import tyro

from gear_sonic.scripts.run_sim_loop import ArgsConfig, main
from gear_sonic.utils.mujoco_sim import unitree_sdk2py_bridge as bridge

FLAG = os.environ["SONIC_DROP_FLAG"]
_orig_init = bridge.ElasticBand.__init__


def _init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)

    def watch():
        while not os.path.exists(FLAG):
            time.sleep(0.05)
        for _ in range(2):
            self.length -= 0.1
            time.sleep(0.7)
        self.enable = False
        print("[autodrop] elastic band released", flush=True)

    threading.Thread(target=watch, daemon=True).start()


bridge.ElasticBand.__init__ = _init

if __name__ == "__main__":
    main(tyro.cli(ArgsConfig))
