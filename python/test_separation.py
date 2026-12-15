r"""
test_separation.py - enforces the generator / detector separation rule (as in GSL).

  * no detector file (python/da_det_*.py, verilog/model/*.py, verilog/sim/*.py)
    imports a generator module (da_gen_*) or an analysis/test module (ana_*, test_*),
    or the hardware model (da_hw_*), or mentions a generator output (_clean.json, _noisy.json, _pa.json)
  * no hardware-model file (da_hw_*.py) imports a generator or detector module
  * no generator file (da_gen_*.py) imports a detector or hardware-model module
Analysis (ana_*) and test (test_*) scripts may use both sides: they score the
detector against the generator's ground truth.

Usage (from D:\GitHub\ADL):  python python\test_separation.py
"""
import ast
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def imported(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__" and node.args:
            if isinstance(node.args[0], ast.Constant):
                mods.add(str(node.args[0].value).split(".")[0])
    return mods


def main():
    det = sorted(glob.glob(os.path.join(HERE, "da_det_*.py")) + glob.glob(os.path.join(ROOT, "verilog", "model", "*.py"))
                 + glob.glob(os.path.join(ROOT, "verilog", "sim", "*.py")))
    gen = sorted(glob.glob(os.path.join(HERE, "da_gen_*.py")))
    hw = sorted(glob.glob(os.path.join(HERE, "da_hw_*.py")))
    bad = []
    for f in det:
        src = open(f, encoding="utf-8").read()
        for m in imported(f):
            if m.startswith(("da_gen", "da_hw", "ana_", "test_")):
                bad.append(f"{os.path.relpath(f, ROOT)} imports {m}")
        for pat in (r"_clean\.json", r"_noisy\.json", r"_pa\.json", r"da_gen_"):
            if re.search(pat, src):
                bad.append(f"{os.path.relpath(f, ROOT)} mentions {pat.replace(chr(92), '')}")
    for f in hw:
        for m in imported(f):
            if m.startswith(("da_gen", "da_det", "ana_", "test_")):
                bad.append(f"{os.path.relpath(f, ROOT)} imports {m}")
    for f in gen:
        for m in imported(f):
            if m.startswith(("da_det", "da_hw")):
                bad.append(f"{os.path.relpath(f, ROOT)} imports {m}")
    print(f"checked {len(det)} detector, {len(hw)} hardware-model and {len(gen)} generator files")
    for b in bad:
        print("  VIOLATION:", b)
    print("PASS: generator and detector are separate" if not bad else f"FAIL: {len(bad)} violation(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
