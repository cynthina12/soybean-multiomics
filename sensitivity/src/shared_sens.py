from pathlib import Path
import hashlib, inspect, sys, json, csv, os, types, time
CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import WORK
ROOT = Path(__file__).resolve().parents[1]
EXP = Path(os.environ.get("PAPER_EXP", WORK)).resolve()
sys.path.insert(0, str(CODE))
R = ROOT / "results"
W = ROOT / "work"
L = ROOT / "logs"
for d in (R, W, L):
    d.mkdir(exist_ok=True, parents=True)

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

design = list(csv.DictReader((ROOT / "design.csv").open()))

def grid(stage):
    cfg = [s for s in design if int(s["stage"]) == stage]
    def cast(v):
        return float(v) if "." in v else int(v)
    center = {s["tag"]: cast(s["base"]) for s in cfg}
    tests = {"base": center}
    for s in cfg:
        for level in ("lower", "upper"):
            tests[s["tag"] + ("_lo" if level == "lower" else "_hi")] = dict(center, **{s["tag"]: cast(s[level])})
    return tests

def shadow(func, changes=(), **deps):
    src = inspect.getsource(func)
    for before, after in changes:
        assert src.count(before) == 1, (func.__name__, before, src.count(before))
        src = src.replace(before, after)
    ns = dict(func.__globals__, **deps)
    exec(compile(src, "<sensitivity:" + func.__name__ + ">", "exec"), ns)
    return ns[func.__name__]

def stamp(*msg):
    print(time.strftime("%F %T"), *msg, flush=True)

def save_json(file, obj):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, default=lambda v: v.item()))
    tmp.replace(file)
