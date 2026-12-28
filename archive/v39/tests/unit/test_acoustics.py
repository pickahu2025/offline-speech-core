import subprocess
import sys
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "models"


def test_onnx_reset_and_adaptation():
    code = "from speechlab.runtime.offline import isolate\nisolate()\nfrom pathlib import Path\nimport numpy as np\nimport sys\nfrom speechlab.detection.vad import Detector\np=Path(sys.argv[1])\nw=np.load(p/'frontend.npz',allow_pickle=False)['echo']\nfor quant in (False,):\n    model=Detector(p,w,quant)\n    a,b=model.stream(True),model.stream(True)\n    block=np.random.default_rng(1).normal(0,.01,(320,6)).astype('f')\n    first=a.push(block)\n    assert np.isfinite(first.audio).all() and 0<=first.human<=1\n    assert b.push(block).human==first.human\n    for _ in range(10):\n        frame=b.push(block)\n        assert np.isfinite(frame.votes).all()\n    assert np.max(abs(b.correction))<=.35001\nassert 'torch' not in sys.modules\n"
    subprocess.run([sys.executable, "-c", code, str(MODELS)], check=True)
