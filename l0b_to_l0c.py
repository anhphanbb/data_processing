"""Port of Ludger's newl0b.f90 four-channel writer. Run with --help."""
import argparse
import math
from decimal import Decimal, localcontext
from pathlib import Path
import shutil

import numpy as np
from netCDF4 import Dataset
from numba import njit, prange

FACTORS = {"p12": 1.2742, "p14": 1.2517}


@njit
def repair(r, noise):
    # Fortran ix is the fast (last) NetCDF axis. In-place order matters.
    nt, ny, nx = r.shape
    bad = (noise == 0) | ~np.isfinite(noise)
    for x in range(nx):
        for y in range(ny):
            if bad[y, x]:
                # gfortran sqrt(-1.d0) produces a negative quiet NaN.
                r.view(np.uint32)[:, y, x] = 0xffc00000
    for x in range(1, nx-1):
        for y in range(1, ny-1):
            if bad[y, x]:
                for t in range(nt):
                    total, n = 0., 0
                    for i in (x-1, x+1):
                        for j in (y-1, y+1):
                            v = r[t, j, i]
                            if v != 0 and math.isfinite(v):
                                total += v
                                n += 1
                    if n:
                        r[t, y, x] = total/n


def read_map(path, shape):
    ny, nx = shape
    m = np.loadtxt(path).reshape(nx, ny, 11, 7).transpose(1, 0, 2, 3)
    if not (np.all(m[..., 0] == np.arange(1, nx+1)[None, :, None])
            and np.all(m[..., 1] == np.arange(1, ny+1)[:, None, None])):
        raise ValueError(f"Unexpected map ordering in {path}")
    idx = m[..., 3:6].astype(np.int32) - [1, 1, 6]
    dist = m[..., 6]
    valid = dist != 0
    if np.any(((idx[..., :2] < 0) | (idx[..., :2] >= [nx, ny]))[valid]):
        raise ValueError(f"Out-of-range map index in {path}")
    w = np.divide(1., dist, where=valid, out=np.zeros_like(dist))
    return np.ascontiguousarray(idx, np.int32), np.ascontiguousarray(w, np.float32)


@njit
def background(b, t, indices, weights):
    total, denom = 0., 0.
    for k in range(len(weights)):
        w = np.float64(weights[k])
        if w == 0:
            continue
        x, y, dt = indices[k]
        v = np.float64(b[min(max(t+dt, 0), len(b)-1), y, x])
        if v <= -2 or v > 100:
            continue
        if v <= 0:
            v = 0.
        total += v*w
        denom += w
    if denom == 0:
        return np.float32(math.sqrt(np.float32(math.pi)))
    # do_mapping skips assignment for NaN or zero. Model fresh zeroed memory.
    return np.float32(total/denom if math.isfinite(total) else 0.)


@njit
def cart(lon, lat, radius):
    phi = lon*math.pi/180.
    theta = (90.-lat)*math.pi/180.
    return (radius*math.sin(theta)*math.cos(phi),
            radius*math.sin(theta)*math.sin(phi), radius*math.cos(theta))


def precise_trig(angle):
    """Round sin and cos to binary64 independently of the platform libm."""
    with localcontext() as ctx:
        ctx.prec = 60
        a = Decimal(float(angle))
        if not a:
            return 0., 1.
        sine, cosine = a, Decimal(1)
        st, ct = sine, cosine
        for k in range(2, 100, 2):
            ct *= -a*a / (k*(k-1))
            st *= -a*a / (k*(k+1))
            sine += st
            cosine += ct
            if abs(ct) < Decimal("1e-55"):
                break
        return float(sine), float(cosine)


def precise_cosine(iss, lat, lon, altitude):
    """Keep Fortran double intermediates, improving only the trig functions."""
    def position(o, a, radius):
        sp, cp = precise_trig(o*math.pi/180.)
        st, ct = precise_trig((90.-a)*math.pi/180.)
        return radius*st*cp, radius*st*sp, radius*ct

    a, o, h = map(float, iss)
    sn, cs = precise_trig(a*3.1415/180.)
    earth = 6378.5*6356.9/math.sqrt((6356.9*cs)**2 + (6378.5*sn)**2)
    sat = position(o, a, earth+h)
    oh = position(float(lon), float(lat), earth+altitude)
    delta = [u-v for u, v in zip(oh, sat)]
    norm_s = math.sqrt(sum(v*v for v in sat))
    norm_d = math.sqrt(sum(v*v for v in delta))
    return np.float32(sum((-u/norm_s)*(v/norm_d) for u, v in zip(sat, delta)))


@njit(parallel=True)
def correct(r, lat, lon, iss, b, idx, weights, factor, altitude):
    # Detect rare binary32 midpoint cases before rounding the product.
    ambiguous = np.zeros(r.shape, np.bool_)
    for t in prange(len(r)):
        a, o, h = iss[t]
        angle = a*3.1415/180.  # ground.f90 uses this approximation only here
        earth = 6378.5*6356.9/math.sqrt((6356.9*math.cos(angle))**2 +
                                      (6378.5*math.sin(angle))**2)
        sat = cart(o, a, earth+h)
        sn = math.sqrt(sat[0]**2 + sat[1]**2 + sat[2]**2)
        for y in range(r.shape[1]):
            for x in range(r.shape[2]):
                v = r[t, y, x]
                if factor:
                    bg = background(b, t, idx[y, x], weights[y, x])
                    v = np.float32(v - factor*bg)
                # Only cosa survives write_awe_l0a. Skipped latitudes have
                # uninitialized cosa in Fortran, use zero deterministically.
                la = np.float64(lat[t, y, x])
                cosine = np.float32(0.)
                if math.isfinite(la) and la != 0:
                    oh = cart(np.float64(lon[t, y, x]), la, earth+altitude)
                    d = (oh[0]-sat[0], oh[1]-sat[1], oh[2]-sat[2])
                    dn = math.sqrt(d[0]**2+d[1]**2+d[2]**2)
                    dot = 0.
                    for k in range(3):
                        dot += (-sat[k]/sn)*(d[k]/dn)
                    cosine = np.float32(dot)
                    # Cosines in [0.5, 1) have a binary32 step of 2**-24.
                    # Use frexp for other magnitudes too.
                    step = math.ldexp(1., math.frexp(dot)[1]-24)
                    if abs(abs(dot-np.float64(cosine))-step/2) <= 32*2.**-53:
                        ambiguous[t, y, x] = True
                        r[t, y, x] = v
                        continue
                r[t, y, x] = v*cosine
    return ambiguous


def convert(p12, maps, output, altitude=87.):
    if not p12.name.startswith("awe_l0b_p12_"):
        raise ValueError("Supply the P12 L0B file")
    sources = {c: p12.with_name(p12.name.replace("_p12_", f"_{c}_"))
               for c in ("bkg", "q20", "p12", "p14")}
    output.mkdir(parents=True, exist_ok=False)
    idx = np.zeros((1, 1, 1, 3), np.int32)
    weights = np.zeros((1, 1, 1), np.float32)
    for c, source in sources.items():
        print("Processing", c, flush=True)
        dest = output / source.name.replace("_l0b_", "_l0c_")
        shutil.copyfile(source, dest)
        with Dataset(dest, "r+") as ds:
            ds.set_auto_maskandscale(False)
            r = ds["Radiance"][:].astype("f4", copy=False)
            if r.ndim != 3 or ds["Noise"].shape != r.shape[1:] or r.shape[1:] != (256, 256):
                raise ValueError("Expected time x 256 x 256 radiance and 256 x 256 noise")
            repair(r, ds["Noise"][:].astype("f4"))
            if c == "bkg":
                b = r
                # Reader overwrites the shared ISS arrays on each read, BKG last.
                iss = np.column_stack([ds["ISS_"+key][:] for key in
                                       ("Latitude", "Longitude", "Altitude")]).astype("f4").astype("f8")
            else:
                if r.shape != b.shape:
                    raise ValueError("Channel dimensions differ")
                if c in FACTORS:
                    idx, weights = read_map(maps/f"bck_to_{c}_grnd_11.map", r.shape[1:])
                lat, lon = ds["Latitude"][:], ds["Longitude"][:]
                if lat.shape != r.shape or lon.shape != r.shape or iss.shape != (len(r), 3):
                    raise ValueError("Invalid geolocation dimensions")
                ambiguous = correct(r, lat, lon, iss,
                        b, idx, weights, FACTORS.get(c, 0.), altitude)
                for t, y, x in zip(*np.nonzero(ambiguous)):
                    r[t, y, x] *= precise_cosine(iss[t], lat[t, y, x], lon[t, y, x], altitude)
            ds["Radiance"][:] = r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("p12", "maps", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument('--altitude', type=float, default=87., help='OH altitude in km')
    convert(**vars(parser.parse_args()))


