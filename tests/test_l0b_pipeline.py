"""Offline tests for starting the pipeline from L0B; no shares, GPU or Numba needed."""
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import io
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_awe_pipeline_batch as batch

core = batch.core
STAMP = '2025001T0137'


def l0b_name(filt, orbit='06292', version='02'):
    return f'awe_l0b_{filt}_{STAMP}_{orbit}_v{version}.nc'


class L0BPipelineTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'validation_outputs'; parent.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.l0b = self.root/'moc'/'l0b'/'2025'/'01_v02'; self.l0b.mkdir(parents=True)
        self.maps = self.root/'maps'; self.maps.mkdir()
        for name in core.L0B_MAP_NAMES: (self.maps/name).write_text('map')
        self.glare = self.root/'glare.csv'; self.glare.write_text('Orbit #\n')

    def write_orbit(self, orbit='06292', filters=core.FILTERS, version='02'):
        for f in filters: (self.l0b/l0b_name(f, orbit, version)).write_bytes(b'l0b')

    def args(self, **changes):
        values = dict(year=2025, month=1, start_step=0, input_level='l0b', l0b_folder=None,
                      l0b_source_root=self.root/'moc'/'l0b', l0b_month_suffix='_v02',
                      l0b_maps=self.maps, l0b_altitude=85.0, glare_csv=self.glare, workers=4,
                      ssh_source=None, save_l0c=False, save_l0d=False, save_l1f=False,
                      save_l1r=True, soc_root=self.root/'soc', save_to_server=False)
        values.update(changes)
        return SimpleNamespace(**values)

    def batch_main(self, *extra):
        out = io.StringIO()
        with redirect_stdout(out):
            code = batch.main(['--year', '2025', '--month', '1', '--start-step', '0',
                               '--no-save-to-server', '--soc-root', str(self.root/'soc'),
                               '--work-root', str(self.root/'work'), '--glare-csv', str(self.glare),
                               '--input-level', 'l0b', '--l0b-source-root', str(self.root/'moc'/'l0b'),
                               '--l0b-maps', str(self.maps), *extra])
        return code, out.getvalue()

    def test_discovers_complete_v02_l0b_month_folder(self):
        self.write_orbit('06292'); self.write_orbit('06293'); self.write_orbit('06292', version='22')
        args = self.args()
        groups = core.discover_inputs(args, {}, None)
        self.assertEqual(list(groups), ['06292', '06293'])
        self.assertEqual(groups['06292']['p12'], self.l0b/l0b_name('p12'))
        self.assertEqual(args.l0b_identity['altitude'], 85.0)
        self.assertEqual(core.discover_inputs(self.args(), {}, {'06293'}).keys(), {'06293'})

    def test_rejects_incomplete_l0b_orbit_and_missing_map(self):
        self.write_orbit(filters=('q20', 'p12', 'p14'))
        with self.assertRaisesRegex(ValueError, r'missing L0B \[.bkg.\]'):
            core.discover_inputs(self.args(), {}, None)
        (self.maps/core.L0B_MAP_NAMES[1]).unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'background map'):
            core.discover_inputs(self.args(), {}, None)

    def test_conversion_precedes_glare_and_is_removed_after(self):
        self.write_orbit()
        args = self.args()
        group = core.discover_inputs(args, {}, None)['06292']
        paths = {level: self.root/'work'/level for level in core.LEVELS}
        for p in paths.values(): p.mkdir(parents=True)
        logs = self.root/'logs'; logs.mkdir()
        calls = []

        def run(command, cwd, log):
            calls.append(command)
            if Path(command[2]).name == 'l0b_to_l0c.py':
                self.assertEqual(command[3:], [str(group['p12']), str(self.maps),
                                               str(core.conversion_folder(paths, '06292')),
                                               '--altitude', '85.0'])
                out = Path(command[5]); out.mkdir()
                for f in core.FILTERS:
                    (out/group[f].name.replace('_l0b_', '_l0c_')).write_bytes(b'l0c')
            else:
                files = command[command.index('--files')+1:]
                self.assertEqual([Path(f).name for f in files],
                                 [f'awe_l0c_{f}_{STAMP}_06292_v02.nc' for f in core.FILTERS])
                self.assertTrue(all(Path(f).is_file() for f in files))

        records = []
        with patch.object(core, 'run_logged', side_effect=run), \
             patch.object(core, 'validate_files') as validate, patch.object(core, 'validate_outputs'):
            core.prepare_l0c('06292', group, paths, args, logs, records)
        self.assertEqual(len(calls), 2)
        self.assertEqual([r['step'] for r in records], ['l0b', 0])
        checked = [Path(c['path']).name for c in validate.call_args[0][0]]
        self.assertTrue(all(name.startswith('awe_l0c_') for name in checked))
        self.assertFalse(core.conversion_folder(paths, '06292').exists())

    def test_failed_conversion_keeps_partial_output_and_skips_glare(self):
        self.write_orbit()
        args = self.args()
        group = core.discover_inputs(args, {}, None)['06292']
        paths = {level: self.root/'work'/level for level in core.LEVELS}
        logs = self.root/'logs'; logs.mkdir()

        def fail(command, cwd, log):
            Path(command[5]).mkdir()
            raise RuntimeError('converter failed')
        with patch.object(core, 'run_logged', side_effect=fail) as run:
            with self.assertRaisesRegex(RuntimeError, 'converter failed'):
                core.prepare_l0c('06292', group, paths, args, logs, [])
        run.assert_called_once()
        self.assertTrue(core.conversion_folder(paths, '06292').is_dir())

    def test_receipt_signature_depends_on_l0b_settings_only_for_l0b(self):
        self.write_orbit()
        args = self.args()
        group = core.discover_inputs(args, {}, None)['06292']
        first = core.fingerprint(group, args)
        self.assertEqual(first, core.fingerprint(group, args))
        args.l0b_identity = dict(args.l0b_identity, altitude=87.0)
        self.assertNotEqual(first, core.fingerprint(group, args))
        # Older L0C-input namespaces have no L0B attributes and still fingerprint.
        l0c = self.args()
        for name in ('input_level', 'l0b_folder', 'l0b_source_root', 'l0b_month_suffix',
                     'l0b_maps', 'l0b_altitude'):
            delattr(l0c, name)
        legacy = core.fingerprint(group, l0c)
        self.assertEqual(legacy, core.fingerprint(group, self.args(input_level='l0c')))
        self.assertNotEqual(legacy, first)

    def test_batch_dry_run_prints_conversion_then_glare(self):
        self.write_orbit('06292'); self.write_orbit('06293')
        with patch.object(core, 'run_logged') as run:
            code, out = self.batch_main('--dry-run', '--orbits', '6293', '--l0b-altitude', '86')
        self.assertEqual(code, 0); run.assert_not_called()
        lines = out.splitlines()
        convert = next(i for i, line in enumerate(lines) if 'l0b_to_l0c.py' in line)
        self.assertIn('--altitude 86.0', lines[convert])
        self.assertIn('06293', lines[convert]); self.assertNotIn('06292', lines[convert])
        self.assertIn('0_copy_and_remove_glare.py', lines[convert+1])
        self.assertIn('awe_l0c_q20_2025001T0137_06293_v02.nc', lines[convert+1])
        self.assertFalse((self.root/'work').exists())

    def test_invalid_combinations_are_rejected(self):
        self.write_orbit()
        for extra in (('--start-step', '1'), ('--ssh-host', 'a@b.edu', '--ssh-root', '/data'),
                      ('--l0b-altitude', '0')):
            with self.subTest(extra=extra), self.assertRaises(SystemExit), \
                 redirect_stdout(io.StringIO()), patch('sys.stderr', io.StringIO()):
                self.batch_main('--dry-run', *extra)

    def test_orbit_runner_dry_run(self):
        self.write_orbit()
        out = io.StringIO()
        with redirect_stdout(out):
            code = core.main(['--year', '2025', '--month', '1', '--no-save-to-server',
                              '--soc-root', str(self.root/'soc'), '--work-root', str(self.root/'work'),
                              '--glare-csv', str(self.glare), '--input-level', 'l0b',
                              '--l0b-folder', str(self.l0b), '--l0b-maps', str(self.maps), '--dry-run'])
        self.assertEqual(code, 0)
        self.assertIn('l0b_to_l0c.py', out.getvalue())
        self.assertIn('--altitude 85.0', out.getvalue())


if __name__ == '__main__': unittest.main()
