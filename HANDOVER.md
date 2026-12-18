# AWE data processing handover · 16 December 2026

Start with [AGENTS.md](AGENTS.md) for machine-specific rules. The active code is in the repository root. [README.md](README.md) includes older configurations. Check [the batch runner](run_awe_pipeline_batch.py) and [the orbit runner](run_awe_pipeline_orbit.py) for current defaults. Keep archive/ for historical comparisons.

**Before resuming, explicitly pass `--no-overwrite`.** The batch runner defaults to overwrite enabled. A month-wide launch could replace completed products. No production run was started for this handover.

## Where processing stands

Local JSON receipts under `pipeline_orbit_state/YYYY/MM/` at handover time

| Year | Month and receipt count |
| --- | --- |
| 2023 | Nov 132 · Dec 380 |
| 2024 | Jan 468 · Apr 426 · Jun 422 · Sep 432 · Nov 432 |
| 2025 | Jan 2 (06291 from L0C via SSH, 06292 from L0B) |

These are file counts. They do not establish complete coverage or current product integrity. Months without local receipts may have products elsewhere. No next month has been selected.

**First task for the next run** — compare the requested month's source orbit IDs with receipts, output files and active work. Record missing inputs, conflicts and unfinished orbits separately. See [the January example](#january-2025-production-run) below.

## Processing sequence

Standard production begins with L0C. Each complete input orbit has bkg, p12, p14 and q20 channels. For months without official L0C, `--input-level l0b` runs the [L0B converter](#l0b-to-l0c-v02) on each orbit first. See [Starting from L0B](#starting-from-l0b).

| Step | Script | Result |
| --- | --- | --- |
| 0 | [Copy and remove glare](0_copy_and_remove_glare.py) | Stage selected L0C files and apply annotations from csv/all_months.csv. Preserve raw files. |
| 1 | [MLSPB](4_and_5_mlspb.py) | Detect solar panel contamination on q20 and write L0D. |
| 2 | [Filter and flat-field](filter_flatfield_to_1lf.py) | Produce four L1F files. Current boxes mode uses a minimum clean interval of 100 frames. |
| 3 | [Regrid](regrid_l1f_to_l1r.py) | Create four L1R files and one MasterNNNNN.mgf grid. |
| 4 | [MLCloud](4_and_5_mlcloud.py) | Classify clouds on q20 and write L1C. |
| 5 | [Coadd](coadd_to_l1a.py) | Produce four L1A files. |
| 6 | [Generate higher levels](generate_l2a_l3a_l3c.py) | L2A and L3A at 2 and 10 km, L3C at 2 km. |

The batch runner groups five orbits by default, allows up to three processing batches plus one preparing or ready, and serializes GPU work within the runner. CPU stages default to 20 workers, with 10 for coadding. Allow disk space for simultaneous work, failed attempts and publication.

## Storage and dependencies

- Raw input defaults to `Y:\soc\l0c\version02`. Local processing uses `E:\soc` and its `_orbit_work` directory. Confirm mapped drives are visible to the launch account and check free space.
- Server publication defaults on under `Y:\soc`. Expect versioned month folders such as `01_v02p1` for L1R, master grids, L1A, L3A and L3C. L1C stays local. L2A stays local by default. Add `--save-l2a` for server publication with `--save-to-server`.
- Processed L0C, L0D and L1F are temporary by default. Use the corresponding save flags when later runs need these intermediates. L1R retention is enabled in the current batch code.
- Check both HDF5 files against [the model manifest](models/manifest.json), [MLCloud settings](config.txt), annotations and calibration inputs. Record versions with the run. Receipt matching alone cannot detect every model, calibration or environment change.
- For remote raw inputs, follow [SSH staging](SSH_INPUTS.md). Supply both `--ssh-host` and `--ssh-root` at step 0. Keep testing separate from any active checkout.

## Launch and recovery

1. Inspect running command lines and parent processes. Include the month, orbit selection and workspace when checking for overlap.

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -in 'python.exe','cmd.exe','conda.exe' } |
  Select-Object ProcessId,ParentProcessId,CommandLine
```

2. Inspect the latest `pipeline_logs/YYYY/MM/<run>/summary.json` and `frame_quality_all_orbits.csv`. Check each receipt's product paths, sizes and modification times. Resolve inaccessible shares before treating files as missing.
3. Choose step 0 for raw L0C, step 1 for existing processed L0C or step 2 for processed L0C plus L0D. Verify prerequisites first. Later-stage failures do not imply that the batch CLI accepts a later start step.
4. From the repository root, use this PowerShell template after setting the variables to the approved year, month, start step and nonempty array of unfinished orbit numbers.

```powershell
if (-not $unfinished) { throw 'No unfinished orbits selected' }
.\run_pipeline_py310.cmd --year $year --month $month --start-step $step --orbits $unfinished --no-overwrite
```

The [launcher](run_pipeline_py310.cmd) activates py310 via Conda and checks TensorFlow GPU visibility. For single-orbit debugging, verify GPU visibility first and use the exact Conda invocation in [AGENTS.md](AGENTS.md). Direct execution of the environment's python.exe can miss CUDA DLLs.

5. Check step logs and retry records for failed orbits. Step 0 failures need investigation. Later stages can retry individual invalid orbits. Publication is atomic per file, so a failed orbit can have partial outputs. Preserve valid files, inspect conflicts and avoid blanket overwrite.
6. Reconcile requested IDs against successes, skips and failures. Review frame quality and verify published products before marking the month complete. Record the command, code revision, settings, log directory and outstanding IDs for the next operator.

## Supporting workflows

- **Glare annotations** — [combine_monthly_csv.py](combine_monthly_csv.py) rebuilds csv/all_months.csv from the workbook or legacy sheets. Compare a separate output first. Changes can invalidate receipt matches.
- **Cloud review** — open [the local labeler](mlcloud_labeler/README.md) with `mlcloud_labeler/launch.cmd`. Check frame alignment before exporting training intervals. [Epoch conversion](epoch_labels.md) requires the original v01 q20 L1R used for labeling. Use convert_cloud_labels_to_epoch.py for one orbit or batch_convert_cloud_labels_to_epoch.py for many. Preserve NetCDF labels and review epoch_continuity_reports/ and epoch_product_reports/.
- **Altitude research** — [remap_orbit_altitude.py](remap_orbit_altitude.py) changes geolocation from 85 to 15 km while preserving radiance. Keep notebooks/altitude_comparison/ experiments separate from production.
- **Post-run transfers** — [copy_awe_products_to_server.py](copy_awe_products_to_server.py) handles completed monthly L1R, L1A, L3A and L3C products. Start with `--dry-run`, check destinations and verify copies. Check L2A separately.
- **Regression tests** — tests/ covers glare, box masking, epoch labels, SSH inputs and L0C conversion. The labeler has its own test_server.py. In activated py310 use importable modules and a fresh Numba cache.

```powershell
$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP ("awe-tests-" + [guid]::NewGuid())
python -m unittest discover -s tests -p "test_*.py"
```

## Starting from L0B

Use `--input-level l0b` with `--start-step 0` in either runner. Before glare removal, each orbit runs `l0b_to_l0c.py` in the workspace under `l0b_to_l0c/NNNNN`. The converted raw L0C is deleted once glare removal validates. A failed conversion leaves its files in place for diagnosis.

| Option | Default |
| --- | --- |
| `--l0b-source-root` | `Y:\moc\l0b`. The month folder is `ROOT\YYYY\MM` plus `--l0b-month-suffix` (`_v02`), e.g. `Y:\moc\l0b\2025\01_v02`. |
| `--l0b-folder` | None. If set, this exact folder is used instead of the root and suffix. |
| `--l0b-maps` | `Y:\soc\public\ludger\awe_newgeo_to_l0c`, which holds both `bck_to_p1?_grnd_11.map` files. |
| `--l0b-altitude` | 85 km |

Receipts for L0B runs also hash the converter, both maps and the altitude. Receipts from L0C-input runs are unchanged. SSH inputs are L0C only and cannot be combined with this option. L0B month folders follow the files' own month assignment. For example, orbit 06291 (2025001T0004) is in `2024\12_v02`, so `2025\01_v02` starts at 06292.

```powershell
.\run_pipeline_py310.cmd --year 2025 --month 1 --start-step 0 --input-level l0b --month-suffix _v02p1 --save-l2a --orbits $unfinished --no-overwrite
```

## L0B to L0C v02

Orbit **00001** (2023326T0103) matched the official files byte for byte across 1,963 frames. All four SHA-256 pairs (bkg, p12, p14, q20) agree in the [saved comparison](validation_outputs/ludger00001/reproduced/comparison.json). This check reviewed existing results only. The converter and tests were not rerun for this handover.

**Suggested next step** — validate a second v02 orbit before generalizing. Follow the [reproduction guide](L0B_TO_L0C.md) with a new output directory, both 11-sample maps and an isolated Numba cache. Orbit 00001 used `--altitude 85`. Confirm the altitude for the new case and compare all four hashes against official references.

On main at `ced7782`, review these untracked files together before committing

- `l0b_to_l0c.py` converts the four channels and replaces Radiance in copies.
- `compare_l0c.py` compares the outputs against official files.
- `tests/test_l0b_to_l0c.py` and `L0B_TO_L0C.md` contain tests and reproduction instructions.

Keep unrelated cache changes and `netCDFv01v02/` separate. Git reported missing notebook files in inaccessible temporary directories. Verify those paths before staging deletions.

## January 2025 production run

Orbit **06291** has a [product receipt](pipeline_orbit_state/2025/01/06291.json). The [run log](pipeline_logs/jan2025_06291_20261216153040.out) reports one completion and zero failures or skips. Month-wide completion remains unverified. See the [run directory](pipeline_logs/2025/01/20261216_153051_944170/) for the summary and frame quality report.

Orbit **06292** was the first full run from L0B on 17 December 2026. It used `--input-level l0b --month-suffix _v02p1 --save-l2a --orbits 6292 --no-overwrite` and finished in 545 s, 169 s of that in conversion. All 15 products match its [receipt](pipeline_orbit_state/2025/01/06292.json). Frame screening removed 7 of 1,910 frames. See the [run directory](pipeline_logs/2025/01/20261217_180041_913240/). The local L1C for 06291 (`E:\soc\l1c\2025\01`) was missing on 17 December, so its receipt no longer matches. Its server products are intact.

Before resuming, identify active processes and verify receipts against products. Preserve completed outputs and select only unfinished orbits. Follow [AGENTS.md](AGENTS.md) for GPU checks and activated py310 launches. Use `run_pipeline_py310.cmd` with explicit year, month and start step for batches. For single orbits use the documented Conda command.

