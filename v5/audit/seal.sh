set -euo pipefail
cd "$(dirname "$0")/.."
source ../env.sh
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
cd "$WORK/v5"
"$PY" -B - <<'PY'
import json
from pathlib import Path
import numpy as np
a=Path("artifacts")
keys=json.loads((a/"inputs/index.json").read_text())
held={k for k in keys if "__full__" not in k}
spec={k+"__"+str(r) for k in keys for r in range(1 if k in held else 11)}
assert len(keys)==132 and len(held)==117 and len(spec)==282
assert {x.stem for x in (a/"models").glob("*.json")}==spec
assert {x.stem for x in (a/"predictions").glob("*.npz")}==held
for k in held:
    with np.load(a/"predictions"/(k+".npz")) as p, np.load(a/"inputs"/(k+".test.npz")) as v:
        assert set(v.files)=={"idx","X","env","id"}
        np.testing.assert_array_equal(p["idx"], v["idx"])
        for name in ["explicit","combined","background","raw_hybrid","dropped"]:
            assert len(p[name])==len(v["idx"]) and np.isfinite(p[name]).all()
        assert 0<=float(p["alpha"])<=1
        np.testing.assert_allclose(p["combined"], p["background"]+p["alpha"]*(p["raw_hybrid"]-p["background"]))
print("282 fits, 117 predictions with matched test matrices.")
PY
find artifacts/inputs artifacts/models artifacts/predictions -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > logs/sealed.tmp
mv logs/sealed.tmp logs/sealed.sha256
