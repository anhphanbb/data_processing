"""Compare raw orbit data, including float bit patterns, attributes and file bytes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**22), b""):
            h.update(block)
    return h.hexdigest()


def attrs(a, b):
    def signature(d, key):
        if key in d.ncattrs():
            v = np.asarray(d.getncattr(key))
            return v.dtype.str, v.shape, v.tobytes()
    return sorted(k for k in set(a.ncattrs()) | set(b.ncattrs())
                  if signature(a, k) != signature(b, k))


def compare(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.dimensions != b.dimensions:
        raise ValueError(f"Incompatible variable {a.name}")
    bits = unequal = masks = count = 0
    maximum = absolute = squares = 0.
    for i in range(0, a.shape[0] if a.ndim else 1, 64):
        s = slice(i, i+64) if a.ndim else Ellipsis
        x, y = a[s], b[s]
        if x.tobytes() == y.tobytes() and a.name != "Radiance":
            continue
        raw = np.dtype(f"V{x.itemsize}")
        bits += int(np.count_nonzero(x.view(raw) != y.view(raw)))
        if x.dtype.kind != "f":
            unequal += int(np.count_nonzero(x != y))
            continue
        masks += int(np.count_nonzero(np.isnan(x) != np.isnan(y)))
        unequal += int(np.count_nonzero((x != y) & ~(np.isnan(x) & np.isnan(y))))
        if a.name == "Radiance":
            valid = np.isfinite(x) & np.isfinite(y)
            err = np.abs(x[valid].astype(float) - y[valid])
            count += err.size
            maximum = max(maximum, float(err.max(initial=0)))
            absolute += err.sum()
            squares += (err*err).sum()
    result = dict(elements=int(a.size), bit_mismatches=bits, value_mismatches=unequal,
                  nan_mask_mismatches=masks, differing_attributes=attrs(a, b))
    if count:
        result.update(finite_pairs=count, max_abs=maximum, mae=absolute/count,
                      rmse=float(np.sqrt(squares/count)))
    return result


def check(path, ref):
    result = dict(generated_sha256=digest(path), reference_sha256=digest(ref))
    with Dataset(path) as a, Dataset(ref) as b:
        for ds in (a, b):
            ds.set_auto_maskandscale(False)
        def dims(ds):
            return {k: (len(v), v.isunlimited()) for k, v in ds.dimensions.items()}
        result.update(differing_attributes=attrs(a, b), same_dimensions=dims(a)==dims(b),
                      different_variables=sorted(set(a.variables)^set(b.variables)))
        result["variables"] = {k: compare(a[k], b[k]) for k in a.variables if k in b.variables}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generated", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    files = sorted(args.generated.glob("awe_l0c_*.nc"))
    if len(files) != 4:
        parser.error("Expected four generated files")
    report = {}
    for path in files:
        item = check(path, args.reference/path.name)
        report[path.name] = item
        print(path.name, item["variables"]["Radiance"], flush=True)
        (args.generated/"comparison.json").write_text(json.dumps(report, indent=2))
