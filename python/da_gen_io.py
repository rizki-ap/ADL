r"""
da_gen_io.py - generator file output: float32 WAV in pascals, JSON with numpy values.
Part of the generator (da_gen_*); see architecture.md.
"""
import numpy as np


def write_wav(path, p, fs):
    import soundfile as sf
    sf.write(path, np.asarray(p, np.float32).T, fs, subtype="FLOAT")


def jsonable(v):
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    return v
