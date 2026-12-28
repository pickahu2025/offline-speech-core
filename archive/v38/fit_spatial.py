import argparse
from pathlib import Path

from speechlab.offline import isolate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    p.add_argument("--out", type=Path, default=Path("models/spatial.npy"))
    args = p.parse_args()
    isolate()
    import numpy as np

    from speechlab.spatial import calibrate

    np.save(args.out, calibrate(args.task / "robot_dev"), allow_pickle=False)
