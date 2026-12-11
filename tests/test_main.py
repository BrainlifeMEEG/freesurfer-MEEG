"""End-to-end tests for freesurfer-MEEG, using a stub recon-all and synthetic data only."""

import json
import os
import stat
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FAKE = os.path.join(APP_DIR, 'tests', 'fake_recon_all.py')


@pytest.fixture
def env(tmp_path):
    """Environment with the stub recon-all on PATH and a dummy license."""
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    stub = bindir / 'recon-all'
    stub.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    license_file = tmp_path / 'fs_license.txt'
    license_file.write_text('someone@example.org\n1\n *key\n')
    fs_home = tmp_path / 'fs_home'
    fs_home.mkdir()
    e = {k: v for k, v in os.environ.items()
         if k not in ('FS_LICENSE', 'FREESURFER_LICENSE', 'SLURM_CPUS_PER_TASK', 'FAKE_RECONALL_MODE')}
    e.update(PATH=f"{bindir}{os.pathsep}{e['PATH']}", FS_LICENSE=str(license_file),
             FREESURFER_HOME=str(fs_home), MPLBACKEND='Agg')
    return e


@pytest.fixture
def t1(tmp_path):
    path = tmp_path / 'sub-01_T1w.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros((16, 16, 16), dtype=np.float32), np.eye(4)), str(path))
    return str(path)


@pytest.fixture
def t1_runs(tmp_path):
    """Three repeated T1 acquisitions of the same sequence."""
    paths = []
    for run in (1, 2, 3):
        path = tmp_path / f'sub-01_run-{run:02d}_T1w.nii.gz'
        nib.save(nib.Nifti1Image(np.zeros((16, 16, 16), dtype=np.float32), np.eye(4)), str(path))
        paths.append(str(path))
    return paths


def run_app(tmp_path, cfg, env):
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    proc = subprocess.run([sys.executable, os.path.join(APP_DIR, 'main.py')],
                          cwd=tmp_path, capture_output=True, text=True, env=env)
    product = json.loads((tmp_path / 'product.json').read_text())['brainlife']
    msgs = [(i['type'], i['msg']) for i in product if 'msg' in i]
    if proc.returncode != 0:
        # a failure must be readable in the job's stderr (.err), not only in product.json
        errors = [m for t, m in msgs if t == 'error']
        assert errors, 'exit code %d without an error item in product.json' % proc.returncode
        for message in errors:
            assert f"ERROR: {message}" in proc.stderr, (message, proc.stderr)
            assert f"ERROR: {message}" not in proc.stdout
    return proc, product, msgs


def messages(msgs, kind=None):
    return [m for t, m in msgs if kind is None or t == kind]


def calls(tmp_path):
    path = tmp_path / 'out_dir' / 'output' / 'scripts' / 'calls.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_fresh_run_succeeds(tmp_path, env, t1):
    proc, product, msgs = run_app(tmp_path, {'t1': t1, 'n_threads': 3}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'Traceback' not in proc.stderr
    assert not messages(msgs, 'error')
    assert any('finished without error' in m for m in messages(msgs, 'success'))
    (call,) = calls(tmp_path)
    args = call['args']
    assert args[:4] == ['-s', 'output', '-i', t1]
    assert '-all' in args and '-parallel' in args
    assert args[args.index('-openmp') + 1] == '3' and call['omp'] == '3'
    assert not {'-hires', '-notal-check', '-cw256', '-expert'} & set(args)
    assert os.path.samefile(call['license'], env['FS_LICENSE'])
    assert os.path.isfile(tmp_path / 'out_dir' / 'output' / 'surf' / 'lh.white')


def test_qc_figures_and_report(tmp_path, env, t1):
    proc, product, msgs = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not messages(msgs, 'warning'), messages(msgs, 'warning')
    for orientation in ('coronal', 'axial', 'sagittal'):
        assert (tmp_path / 'out_figs' / f'{orientation}.png').stat().st_size > 1000
    assert sum(1 for item in product if item['type'] == 'image/png') == 3
    report_dir = tmp_path / 'out_report'
    report = (report_dir / 'index.html').read_text()
    assert 'Parameters' in report
    assert 'href="html/recon-all-tail.txt"' in report
    assert 'finished without error' in (report_dir / 'html' / 'recon-all-tail.txt').read_text()
    assert os.path.getsize(tmp_path / 'product.json') < 1_000_000


def test_threads_default_to_slurm_allocation(tmp_path, env, t1):
    env['SLURM_CPUS_PER_TASK'] = '2'
    proc, _, _ = run_app(tmp_path, {'t1': t1, 'n_threads': None}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert calls(tmp_path)[0]['omp'] == '2'


def test_optional_flags_are_passed(tmp_path, env, t1):
    cfg = {'t1': t1, 'hires': True, 'notal_check': True, 'cw256': True,
           'expert': 'mris_inflate -n 15\n# a comment\n\nmri_segment -wsizemm 3'}
    proc, _, _ = run_app(tmp_path, cfg, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    args = calls(tmp_path)[0]['args']
    assert {'-hires', '-notal-check', '-cw256'} <= set(args)
    expert_file = args[args.index('-expert') + 1]
    assert open(expert_file).read().splitlines() == ['mris_inflate -n 15', 'mri_segment -wsizemm 3']


def test_blank_config_values_mean_defaults(tmp_path, env, t1):
    proc, _, _ = run_app(tmp_path, {'t1': t1, 'hires': '', 'notal_check': '', 'cw256': '',
                                    'n_threads': '', 'expert': ''}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not {'-hires', '-notal-check', '-cw256', '-expert'} & set(calls(tmp_path)[0]['args'])


def test_interrupted_run_is_resumed(tmp_path, env, t1):
    scripts = tmp_path / 'out_dir' / 'output' / 'scripts'
    (tmp_path / 'out_dir' / 'output' / 'mri' / 'orig').mkdir(parents=True)
    (tmp_path / 'out_dir' / 'output' / 'mri' / 'orig' / '001.mgz').write_bytes(b'x')
    scripts.mkdir(parents=True)
    (scripts / 'IsRunning.lh+rh').write_text('left by a killed job')
    proc, _, msgs = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any('resuming' in m for m in messages(msgs, 'info'))
    assert '-i' not in calls(tmp_path)[0]['args']
    assert not list(scripts.glob('IsRunning*'))


def test_finished_run_is_not_repeated(tmp_path, env, t1):
    proc, _, _ = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    env['FAKE_RECONALL_MODE'] = 'fail'   # would fail if recon-all were called again
    proc, _, msgs = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any('already finished' in m for m in messages(msgs, 'info'))
    assert len(calls(tmp_path)) == 1


def test_recon_all_failure_is_reported_cleanly(tmp_path, env, t1):
    env['FAKE_RECONALL_MODE'] = 'fail'
    proc, _, msgs = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 1
    assert 'Traceback' not in proc.stderr
    errors = messages(msgs, 'error')
    assert any('exit code 1' in m and '#@# Talairach' in m for m in errors)
    assert any('notal_check' in m for m in errors)          # hint
    assert any('Talairach failed' in m for m in errors)     # last recon-all output


def test_incomplete_output_is_an_error(tmp_path, env, t1):
    env['FAKE_RECONALL_MODE'] = 'incomplete'
    proc, _, msgs = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 1
    assert any('missing or empty' in m and 'mri/aseg.mgz' in m for m in messages(msgs, 'error'))


def test_missing_license_is_an_error(tmp_path, env, t1):
    del env['FS_LICENSE']
    proc, _, msgs = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 1
    assert any('license not found' in m for m in messages(msgs, 'error'))
    assert not (tmp_path / 'out_dir' / 'output').exists()


def test_missing_recon_all_is_an_error(tmp_path, env, t1):
    env['PATH'] = '/usr/bin:/bin'
    proc, _, msgs = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 1
    assert any('recon-all not found' in m for m in messages(msgs, 'error'))


@pytest.mark.parametrize('cfg, expected', [
    ({}, "Missing required config parameter(s): t1"),
    ({'t1': 'does/not/exist.nii.gz'}, 'T1 image not found'),
    ({'t1': '@t1', 'hires': 'maybe'}, "'hires' must be true or false"),
    ({'t1': '@t1', 'n_threads': 'many'}, "'n_threads' must be a positive integer"),
    ({'t1': '@t1', 'n_threads': 0}, "'n_threads' must be between 1 and 256"),
    ({'t1': '@t1', 'expert': 'mris_inflate -n 15; rm -rf /'}, 'without shell characters'),
    ({'t1': '@t1', 'expert': 12}, "'expert' must be text"),
    ({'t1': []}, "non-empty list"),
    ({'t1': ['@t1', 3]}, "non-empty list"),
    ({'t1': ['@t1', '']}, "non-empty list"),
    ({'t1': 5}, "non-empty list"),
    ({'t1': ['@t1', '@t1']}, 'more than once'),
    ({'t1': ['@t1', 'does/not/exist.nii.gz']}, 'T1 image not found'),
])
def test_invalid_config_is_a_clean_error(tmp_path, env, t1, cfg, expected):
    cfg = {k: ([t1 if x == '@t1' else x for x in v] if isinstance(v, list) else (t1 if v == '@t1' else v))
           for k, v in cfg.items()}
    proc, _, msgs = run_app(tmp_path, cfg, env)
    assert proc.returncode == 1
    assert 'Traceback' not in proc.stderr
    assert any(expected in m for m in messages(msgs, 'error')), msgs
    assert not (tmp_path / 'out_dir' / 'output').exists()


def test_wrong_file_type_and_4d_volume(tmp_path, env):
    text = tmp_path / 't1.txt'
    text.write_text('not an image')
    proc, _, msgs = run_app(tmp_path, {'t1': str(text)}, env)
    assert proc.returncode == 1 and any('must be a .nii' in m for m in messages(msgs, 'error'))

    four_d = tmp_path / 'fmri.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8, 5), dtype=np.float32), np.eye(4)), str(four_d))
    proc, _, msgs = run_app(tmp_path, {'t1': str(four_d)}, env)
    assert proc.returncode == 1 and any('single 3D volume' in m for m in messages(msgs, 'error'))


def test_resolution_and_fov_advice(tmp_path, env):
    path = tmp_path / 'wide.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), np.diag([0.8, 0.8, 40.0, 1])), str(path))
    proc, _, msgs = run_app(tmp_path, {'t1': str(path)}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any('finer than 1 mm' in m for m in messages(msgs, 'info'))
    assert any('exceeds 256 mm' in m and 'cw256' in m for m in messages(msgs, 'warning'))


# --- several T1 volumes (repeated runs averaged by recon-all) --------------------------

def test_several_t1_volumes_are_all_passed_in_order(tmp_path, env, t1_runs):
    proc, _, msgs = run_app(tmp_path, {'t1': t1_runs}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not messages(msgs, 'error')
    args = calls(tmp_path)[0]['args']
    assert args[:2] == ['-s', 'output']
    assert [args[i + 1] for i, a in enumerate(args) if a == '-i'] == t1_runs
    assert args.count('-i') == 3 and '-all' in args
    imported = sorted(p.name for p in (tmp_path / 'out_dir' / 'output' / 'mri' / 'orig').glob('*.mgz'))
    assert imported == ['001.mgz', '002.mgz', '003.mgz']
    info = messages(msgs, 'info')
    assert any('3 T1 volumes given' in m and 'averages' in m for m in info)
    assert all(any(f'T1 {i} of 3 ({os.path.basename(p)})' in m for m in info)
               for i, p in enumerate(t1_runs, start=1))
    assert not messages(msgs, 'warning'), messages(msgs, 'warning')
    report = (tmp_path / 'out_report' / 'index.html').read_text()
    assert all(os.path.basename(p) in report for p in t1_runs)


def test_any_number_of_volumes_is_accepted(tmp_path, env, t1_runs):
    proc, _, _ = run_app(tmp_path, {'t1': t1_runs[:2]}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert calls(tmp_path)[0]['args'].count('-i') == 2


def test_list_with_one_path_equals_a_single_path(tmp_path, env, t1):
    proc, _, msgs = run_app(tmp_path, {'t1': [t1]}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert calls(tmp_path)[0]['args'][:4] == ['-s', 'output', '-i', t1]
    assert not any('volumes given' in m for m in messages(msgs, 'info'))
    assert any(m.startswith('T1 sub-01_T1w.nii.gz:') for m in messages(msgs, 'info'))


def _orig_volumes(tmp_path, n):
    orig = tmp_path / 'out_dir' / 'output' / 'mri' / 'orig'
    orig.mkdir(parents=True)
    for i in range(1, n + 1):
        (orig / f'{i:03d}.mgz').write_bytes(b'x')


def test_resume_needs_every_volume_imported(tmp_path, env, t1_runs):
    # Killed during the import: only 1 of the 3 volumes is in mri/orig, so a resume would lose
    # two runs. The run must start over from all the inputs instead.
    _orig_volumes(tmp_path, 1)
    proc, _, msgs = run_app(tmp_path, {'t1': t1_runs}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any('Found 1 imported volume(s)' in m and '3 T1 input(s)' in m for m in messages(msgs, 'info'))
    args = calls(tmp_path)[0]['args']
    assert args.count('-i') == 3
    assert len(list((tmp_path / 'out_dir' / 'output' / 'mri' / 'orig').glob('*.mgz'))) == 3


def test_interrupted_run_with_all_volumes_imported_is_resumed(tmp_path, env, t1_runs):
    _orig_volumes(tmp_path, 3)
    scripts = tmp_path / 'out_dir' / 'output' / 'scripts'
    scripts.mkdir(parents=True)
    (scripts / 'IsRunning.lh+rh').write_text('left by a killed job')
    proc, _, msgs = run_app(tmp_path, {'t1': t1_runs}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any('resuming' in m for m in messages(msgs, 'info'))
    assert '-i' not in calls(tmp_path)[0]['args']


def _volume(tmp_path, name, shape=(16, 16, 16), zooms=(1.0, 1.0, 1.0)):
    path = tmp_path / name
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.diag([*zooms, 1])), str(path))
    return str(path)


def test_volumes_with_different_voxel_sizes_are_refused(tmp_path, env):
    # same matrix, different voxel size: the two acquisitions are not on one grid
    run1 = _volume(tmp_path, 'run1.nii.gz', shape=(12, 16, 16), zooms=(0.9, 0.875, 0.875))
    run2 = _volume(tmp_path, 'run2.nii.gz', shape=(12, 16, 16), zooms=(1.0, 1.0, 1.0))
    proc, product, msgs = run_app(tmp_path, {'t1': [run1, run2]}, env)
    assert proc.returncode == 1
    assert 'Traceback' not in proc.stderr
    errors = messages(msgs, 'error')
    assert any('do not all have the same matrix size and voxel size' in m for m in errors), errors
    detail = next(m for m in errors if 'do not all have the same' in m)
    # the message names every volume with its own matrix and voxel size (exact, not rounded)
    assert 'run1.nii.gz: matrix 12 x 16 x 16, voxel size 0.9 x 0.875 x 0.875 mm' in detail
    assert 'run2.nii.gz: matrix 12 x 16 x 16, voxel size 1 x 1 x 1 mm' in detail
    assert any('does not resample or repair' in m and 'converted to NIfTI' in m for m in errors)
    # refused before recon-all was involved at all
    assert not (tmp_path / 'out_dir' / 'output').exists()
    assert not (tmp_path / 'out_report' / 'index.html').exists()
    assert not any('volumes given' in m for m in messages(msgs, 'info'))


def test_volumes_with_different_matrix_sizes_are_refused(tmp_path, env):
    run1 = _volume(tmp_path, 'run1.nii.gz', shape=(16, 16, 16))
    run2 = _volume(tmp_path, 'run2.nii.gz', shape=(16, 16, 20))
    proc, _, msgs = run_app(tmp_path, {'t1': [run1, run2]}, env)
    assert proc.returncode == 1
    detail = next(m for m in messages(msgs, 'error') if 'do not all have the same' in m)
    assert 'matrix 16 x 16 x 16' in detail and 'matrix 16 x 16 x 20' in detail
    assert not (tmp_path / 'out_dir' / 'output').exists()


def test_a_third_volume_on_another_grid_is_caught(tmp_path, env, t1_runs):
    odd = _volume(tmp_path, 'odd.nii.gz', zooms=(1.0, 1.0, 1.2))
    proc, _, msgs = run_app(tmp_path, {'t1': t1_runs[:2] + [odd]}, env)
    assert proc.returncode == 1
    assert any('odd.nii.gz' in m and 'do not all have the same' in m for m in messages(msgs, 'error'))


def test_rounding_noise_in_voxel_size_is_accepted(tmp_path, env):
    run1 = _volume(tmp_path, 'run1.nii.gz', zooms=(1.0, 1.0, 1.0))
    run2 = _volume(tmp_path, 'run2.nii.gz', zooms=(1.0004, 0.9996, 1.0))
    proc, _, msgs = run_app(tmp_path, {'t1': [run1, run2]}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not messages(msgs, 'error')


def test_resolution_and_fov_advice_with_several_volumes(tmp_path, env):
    runs = [_volume(tmp_path, f'wide{i}.nii.gz', shape=(8, 8, 8), zooms=(0.8, 0.8, 40.0)) for i in (1, 2)]
    proc, _, msgs = run_app(tmp_path, {'t1': runs}, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any('finer than 1 mm' in m for m in messages(msgs, 'info'))
    assert any('exceeds 256 mm' in m for m in messages(msgs, 'warning'))


def test_motioncor_failure_with_several_volumes_has_a_hint(tmp_path, env, t1_runs):
    env['FAKE_RECONALL_MODE'] = 'fail_motioncor'
    proc, _, msgs = run_app(tmp_path, {'t1': t1_runs}, env)
    assert proc.returncode == 1
    assert 'Traceback' not in proc.stderr
    errors = messages(msgs, 'error')
    assert any('exit code 1' in m and '#@# MotionCor' in m for m in errors)
    assert any('averaging the 3 T1 volumes' in m and 'same sequence' in m for m in errors)


def test_motioncor_failure_with_one_volume_has_no_averaging_hint(tmp_path, env, t1):
    env['FAKE_RECONALL_MODE'] = 'fail_motioncor'
    proc, _, msgs = run_app(tmp_path, {'t1': t1}, env)
    assert proc.returncode == 1
    errors = messages(msgs, 'error')
    assert any('exit code 1' in m and '#@# MotionCor' in m for m in errors)
    assert not any('averaging' in m for m in errors)
