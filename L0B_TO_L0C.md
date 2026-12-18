# Reproducing AWE L0C v02

Run from the repository root in the activated py310 environment. The converter
requires NumPy, Numba and netCDF4. Give it one P12 path, the directory containing
the two 11-sample maps, and a **new** output directory. The other L0B files are
located by channel name in the same directory. The converter never opens an L0C
reference file. The separate comparison command writes comparison.json beside
the generated files.

```powershell
$src = 'Y:\moc\l0b\2023\11_v02\awe_l0b_p12_2023326T0103_00001_v02.nc'
$maps = 'Y:\soc\public\ludger\awe_newgeo_to_l0c'
$out = 'validation_outputs\orbit00001_repeat'
$ref = 'Y:\soc\l0c\version02\2023\11'
$env:NUMBA_CACHE_DIR = "$PWD\.numba_test_cache\l0c"
python l0b_to_l0c.py $src $maps $out --altitude 85
python compare_l0c.py $out $ref
python -m unittest discover -s tests -p test_l0b_to_l0c.py
```

## What changed for v02

The active ground.f90 uses 87 km, the converter default. The baseline at 87 km
differed in 98,590,313 P12, 99,166,462 P14 and 97,844,124 Q20 radiance values.
BKG was numerically identical. The Q20 output/input ratio estimates the
viewing-angle cosine where bad-pixel repair did not change the input. For
ISS geocentric radius S, angle g between the ISS and pixel position vectors,
and viewing angle a, the inferred emission radius is S sin(a) / sin(a + g).
Subtracting the local Earth radius gave a median height of 85 km in each of
frames 0, 500, 1000 and 1962. Use **--altitude 85** for this v02 case.

The port follows the active four-channel path in newl0b.f90, rd_awe_l0a.f90,
ground.f90 and mapping.f90. Only Radiance is overwritten in each copied file.
It excludes the separately named v21 auxiliary background file, disabled
scaling and Stockwell branches, and ground coordinates the writer discards.

- Repair uses diagonal neighbors in Fortran order and negative quiet NaNs.
- Background uses bck_to_p12_grnd_11.map and bck_to_p14_grnd_11.map,
  float32 weights, double accumulation and factors 1.2742 and 1.2517.
- Undefined skipped assignments in the Fortran mapping and angle routines
  are initialized to zero. No valid mapping weights gives sqrt(pi) as in the source.
- A float32 rounding boundary at P14 zero-based (time, y, x) = (372, 83, 123)
  caused a one-step difference on Windows. Near such boundaries the converter
  reevaluates sine and cosine with decimal series before rounding each to
  float64. All channels use the same rule without a pixel-specific override.

## Second orbit: 06291 (2025001T0004)

On 17 December 2026 orbit 06291 was converted at `--altitude 85` from
`Y:\moc\l0b\2024\12_v02`. It was compared with Ludger's official v02 L0C from
`awex2:/awedata2/temp_v2/tmp_202412`. All four files matched byte for byte
across 1,933 frames, with no bit, NaN, dimension or attribute differences.
Conversion took 2.5 minutes. The pipeline's `--input-level l0b` default of
85 km comes from these two orbits.

| Channel | SHA-256 of both files |
| --- | --- |
| bkg | e59da1b10e2a9114fdf93b886690dc0d5abb4a273e9a4eb19c302fa246c2ef8a |
| p12 | e83d967842abcea0ceb93bad28601f3aa3ca106bd2ace2d0e6c49c6e11817f5c |
| p14 | a38b97581b3b74d483843cd14b7bbcdd6ca6ff2b797b046101e55c850750094d |
| q20 | a51baf0f1c290d25fe20c1a2c6335adc666692928db186f23f06d2efb01dfbdd |

## Validation scope

The comparison checks whole-file SHA-256, raw variable bits with automatic
masking and scaling off, numerical values, NaN locations, dimensions and
attributes. A matching SHA-256 covers the NetCDF container as well as the
science arrays. Results are for 2023326T0103 orbit 00001 only. Other library
versions can affect floating-point rounding and compressed file bytes.
The test used Python 3.10.16, NumPy 1.26.0, Numba 0.67.0, netCDF4 1.7.2
and HDF5 1.14.4 on Windows.

All four regenerated files matched the official files byte for byte across 1,963 frames. All 514,588,672 Radiance elements matched, including NaN bits.

| Channel | SHA-256 of both files |
| --- | --- |
| bkg | 9b44d1c73557c24291c9d88834df1c7bc066a7506b51a50ae0448c636c252663 |
| p12 | d63de8b0d398b3de0bdfea8362e01c1d4da2d01c5a88a5e18c65af6ead598f18 |
| p14 | e59c7b7ef0eea242a2886a2db919bbef9a590bcb4200cab0bd5748516ef9d56a |
| q20 | 9e3c9f65d65fd554ee95eae02486921f73f61f40c73118f689e1270a2afcdb2c |
