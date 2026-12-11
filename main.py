"""
FreeSurfer recon-all for M/EEG head modelling.

Runs FreeSurfer's cortical reconstruction (recon-all) on one or more T1-weighted
MRI volumes and checks that the result contains everything the MNE
source-modelling apps need (BEM, coregistration, source space, forward model,
label time courses). Several volumes (e.g. repeated runs of the same sequence)
are passed to recon-all as repeated -i options, which registers (motion
correction) and averages them into a single subject.

Inputs:
    - t1: Path to a T1-weighted NIfTI (or MGZ) volume, or a list of paths to
      several volumes (any number, all averaged into one subject; they must
      share one matrix size and voxel size, otherwise the app stops with an error)
    - hires: Pass -hires to recon-all (sub-millimetre surfaces; much slower)
    - notal_check: Pass -notal-check (skip the Talairach alignment failure check)
    - cw256: Pass -cw256 (for volumes with a field of view larger than 256 mm)
    - n_threads: Threads for recon-all (default: the CPUs allocated to the job)
    - expert: Optional recon-all expert options (one "command options" per line)

Outputs:
    - out_dir/output/: the FreeSurfer subject directory (datatype neuro/freesurfer)
    - out_figs/{coronal,axial,sagittal}.png: white and pial surfaces on the T1
    - out_report/index.html: MNE Report with parameters, QC figures and log excerpt
    - product.json: input summary, warnings, timing and the QC figures
"""

# Copyright (c) 2026 brainlife.io
#
# This app runs FreeSurfer recon-all so that MEG/EEG source-modelling apps have a
# subject directory to work from.
#
# Author: Maximilien Chaumon (https://github.com/dnacombo)

import sys
import os
import re
import glob
import html
import shutil
import subprocess
import time
from collections import deque
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'brainlife_utils'))

# Standard imports
import mne
import nibabel as nib
import matplotlib.pyplot as plt

# Import shared utilities
from brainlife_utils import (
    load_config,
    setup_matplotlib_backend,
    ensure_output_dirs,
    create_product_json,
    add_info_to_product,
    add_image_to_product,
)

# Set up matplotlib for headless execution
setup_matplotlib_backend()
mne.set_log_level('WARNING')

# The neuro/freesurfer datatype requires the subject directory to be called "output".
SUBJECT = 'output'
SUBJECTS_DIR = os.path.abspath('out_dir')
SUBJECT_DIR = os.path.join(SUBJECTS_DIR, SUBJECT)
LOG_PATH = os.path.join(SUBJECT_DIR, 'scripts', 'recon-all.log')
DONE_PATH = os.path.join(SUBJECT_DIR, 'scripts', 'recon-all.done')
EXPERT_PATH = os.path.abspath('expert.opts')

# What the MNE source-modelling apps read from a FreeSurfer subject.
REQUIRED_FILES = (
    ['mri/orig.mgz', 'mri/T1.mgz', 'mri/brain.mgz', 'mri/brainmask.mgz',
     'mri/aseg.mgz', 'mri/aparc+aseg.mgz', 'mri/transforms/talairach.xfm']
    + [f'surf/{hemi}.{surf}' for hemi in ('lh', 'rh')
       for surf in ('white', 'pial', 'inflated', 'sphere', 'sphere.reg')]
    + [f'label/{hemi}.aparc.annot' for hemi in ('lh', 'rh')]
)
MAX_FIGURES_BASE64 = 600_000   # keep product.json well under its 1 MB limit
QC_ORIENTATIONS = ('coronal', 'axial', 'sagittal')

product_items = []


def _fail(*messages):
    """Record each message as an error item in product.json, print it to stderr (the job's
    .err file, where a failure is looked for) and exit with status 1."""
    for message in messages:
        print(f"ERROR: {message}", file=sys.stderr, flush=True)
        add_info_to_product(product_items, message, 'error')
    create_product_json(product_items)
    sys.exit(1)


def _config_bool(key):
    """Read an optional boolean config key (missing or blank means False)."""
    value = config.get(key)
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ('true', 'false'):
        return value.strip().lower() == 'true'
    _fail(f"Config parameter '{key}' must be true or false (got {value!r}).")


def _duration(seconds):
    hours, rest = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min {secs:02d} s"


def _tail(path, n_lines):
    """Last n_lines of a text file ([] if it does not exist)."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 200_000))
            return f.read().decode(errors='replace').splitlines()[-n_lines:]
    except OSError:
        return []


# Ensure output directories exist
ensure_output_dirs('out_dir', 'out_figs', 'out_report')

# Load configuration
config = load_config()
# Not require_config_keys(): it only writes product.json and exits without saying anything on stderr.
if config.get('t1') is None:
    _fail("Missing required config parameter(s): t1")

# --- Validate parameters -------------------------------------------------------
hires = _config_bool('hires')
notal_check = _config_bool('notal_check')
cw256 = _config_bool('cw256')

# 't1' is one path, or a list of paths when several T1-weighted volumes are given
# (brainlife.io passes a list for its multi-file input).
t1_value = config['t1']
if isinstance(t1_value, str):
    t1_value = [t1_value]
if (not isinstance(t1_value, list) or not t1_value
        or not all(isinstance(p, str) and p.strip() for p in t1_value)):
    _fail("Config parameter 't1' must be the path to a T1-weighted image, or a non-empty list "
          f"of such paths (got {config['t1']!r}).")
t1_paths = [os.path.abspath(p) for p in t1_value]
if len({os.path.realpath(p) for p in t1_paths}) != len(t1_paths):
    _fail("Config parameter 't1' lists the same T1 image more than once.")

t1_images = []   # one dict per input volume: path, name, shape, zooms, fov
for t1 in t1_paths:
    name = os.path.basename(t1)
    if not os.path.isfile(t1):
        _fail(f"T1 image not found: {t1}")
    if not re.search(r'\.(nii|nii\.gz|mgz|mgh)$', t1, re.IGNORECASE):
        _fail(f"T1 image must be a .nii, .nii.gz, .mgz or .mgh file (got {name}).")
    try:
        header = nib.load(t1).header   # reads the header only, not the voxel data
        shape = tuple(int(s) for s in header.get_data_shape())
        zooms = tuple(float(z) for z in header.get_zooms()[:3])
    except Exception as exc:
        _fail(f"Could not read the T1 image {name}: {exc}")
    if len(shape) == 4 and shape[3] == 1:
        shape = shape[:3]
    if len(shape) != 3 or len(zooms) != 3:
        _fail(f"The T1 image {name} must be a single 3D volume (got shape {shape}).")
    t1_images.append({'path': t1, 'name': name, 'shape': shape, 'zooms': zooms,
                      'fov': tuple(s * z for s, z in zip(shape, zooms))})
n_t1 = len(t1_images)
min_zoom = min(min(img['zooms']) for img in t1_images)
max_fov = max(max(img['fov']) for img in t1_images)

n_threads = config.get('n_threads')
available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
if n_threads is None:
    try:
        n_threads = int(os.environ.get('SLURM_CPUS_PER_TASK', ''))
    except ValueError:
        n_threads = available_cpus
else:
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, str)) or not str(n_threads).strip().isdigit():
        _fail(f"Config parameter 'n_threads' must be a positive integer (got {n_threads!r}).")
    n_threads = int(n_threads)
if not 1 <= n_threads <= 256:
    _fail(f"Config parameter 'n_threads' must be between 1 and 256 (got {n_threads}).")

expert = config.get('expert')
expert_lines = []
if expert is not None:
    if not isinstance(expert, str):
        _fail(f"Config parameter 'expert' must be text (got {type(expert).__name__}).")
    expert_lines = [line.strip() for line in expert.splitlines()
                    if line.strip() and not line.strip().startswith('#')]
    unsafe = [line for line in expert_lines if re.search(r'[;&|`$<>(){}\\]', line)]
    if unsafe:
        _fail("Expert options must be plain 'command options' lines without shell "
              f"characters (; & | ` $ < > ( ) {{ }} \\). Offending line: {unsafe[0]!r}")

# --- Summarise the input and warn about likely problems ------------------------
def _geometry(img):
    return (f"matrix {' x '.join(map(str, img['shape']))}, "
            f"voxel size {' x '.join(f'{round(z, 3):g}' for z in img['zooms'])} mm, "
            f"field of view {' x '.join(f'{f:.0f}' for f in img['fov'])} mm")


for index, img in enumerate(t1_images, start=1):
    label = f"T1 {img['name']}" if n_t1 == 1 else f"T1 {index} of {n_t1} ({img['name']})"
    add_info_to_product(product_items, f"{label}: {_geometry(img)}.", 'info')
if n_t1 > 1:
    # recon-all can only average volumes on one grid: its MotionCor step (mri_robust_template)
    # stops with "different voxel sizes" / "mismatched dimensions" otherwise, after the run has
    # started. The app does not resample or repair input files, so it refuses them up front.
    first = t1_images[0]
    if any(img['shape'] != first['shape']
           or any(abs(a - b) > 1e-3 for a, b in zip(img['zooms'], first['zooms']))
           for img in t1_images[1:]):
        _fail("The T1 volumes do not all have the same matrix size and voxel size, so recon-all "
              "cannot average them: "
              + "; ".join(f"{img['name']}: {_geometry(img)}" for img in t1_images) + ".",
              "Nothing was run, and the app does not resample or repair input volumes. Select "
              "repeated acquisitions of the same sequence, or use one volume. If these were "
              "acquired with the same protocol, check how they were converted to NIfTI.")
    add_info_to_product(
        product_items,
        f"{n_t1} T1 volumes given: recon-all registers them to each other (motion correction) "
        "and averages them into one subject.", 'info')
if min_zoom < 0.95 and not hires:
    add_info_to_product(
        product_items,
        "The T1 has voxels finer than 1 mm: recon-all resamples it to 1 mm, which is plenty "
        "for M/EEG head models. Set 'hires' only if you need sub-millimetre surfaces "
        "(it makes recon-all much slower).", 'info')
if hires and min_zoom >= 1.0:
    add_info_to_product(
        product_items,
        "'hires' is set but the T1 voxels are 1 mm or larger; it only slows recon-all down.", 'warning')
if max_fov > 256 and not cw256:
    add_info_to_product(
        product_items,
        f"The T1 field of view ({max_fov:.0f} mm) exceeds 256 mm. If recon-all stops while "
        "conforming the volume, rerun with 'cw256' set.", 'warning')
if n_threads > available_cpus:
    add_info_to_product(
        product_items,
        f"n_threads={n_threads} exceeds the {available_cpus} CPU(s) available to this job.", 'warning')

# --- FreeSurfer environment ----------------------------------------------------
fs_home = os.environ.get('FREESURFER_HOME', '/opt/freesurfer')
license_file = next(
    (c for c in (os.environ.get('FS_LICENSE'), os.path.join(fs_home, 'license.txt'),
                 os.path.join(fs_home, '.license'))
     if c and os.path.isfile(c) and os.access(c, os.R_OK) and os.path.getsize(c) > 0), None)
if license_file is None:
    _fail("FreeSurfer license not found. Provide FS_LICENSE (path) or FREESURFER_LICENSE (text) "
          f"in the compute resource environment, or place license.txt in {fs_home}.")

env = os.environ.copy()
setup_script = os.path.join(fs_home, 'SetUpFreeSurfer.sh')
if os.path.isfile(setup_script):
    # Same environment as `source SetUpFreeSurfer.sh` (MNI tools, Perl libraries, ...).
    probe = subprocess.run(['bash', '-c', 'source "$1" >/dev/null 2>&1; env -0', 'bash', setup_script],
                           env=env, capture_output=True)
    if probe.returncode == 0:
        env = {k: v for k, _, v in (item.partition('=') for item in probe.stdout.decode(errors='replace').split('\0'))
               if k and not k.startswith('BASH_FUNC')}
env.update({'FREESURFER_HOME': fs_home, 'FS_LICENSE': license_file,
            'SUBJECTS_DIR': SUBJECTS_DIR, 'OMP_NUM_THREADS': str(n_threads)})

if shutil.which('recon-all', path=env.get('PATH')) is None:
    _fail(f"recon-all not found on PATH. Run this app in the FreeSurfer image "
          f"(brainlifemeeg/mne-freesurfer); FREESURFER_HOME={fs_home}.")

try:
    with open(os.path.join(fs_home, 'build-stamp.txt')) as f:
        fs_version = f.read().strip()
except OSError:
    fs_version = 'unknown'

# --- Run recon-all ---------------------------------------------------------------
# recon-all imports every -i volume first, as mri/orig/001.mgz, 002.mgz, ... A previous
# attempt can only be resumed (without -i) when all the inputs were imported; if it was
# killed during the import, or used another number of volumes, start over.
n_imported = len(glob.glob(os.path.join(SUBJECT_DIR, 'mri', 'orig', '[0-9][0-9][0-9].mgz')))
if os.path.isfile(DONE_PATH):
    run_mode = 'complete'
elif n_imported == n_t1:
    run_mode = 'resume'
else:
    run_mode = 'fresh'
    if n_imported:
        add_info_to_product(
            product_items,
            f"Found {n_imported} imported volume(s) in out_dir/output but {n_t1} T1 input(s) are "
            "given: starting recon-all again from the inputs.", 'info')
    shutil.rmtree(SUBJECT_DIR, ignore_errors=True)   # leftovers of an interrupted import

command = None
elapsed = 0.0
if run_mode == 'complete':
    add_info_to_product(product_items, "recon-all had already finished in out_dir/output; "
                        "skipping it and re-running the checks and figures.", 'info')
else:
    command = ['recon-all', '-s', SUBJECT]
    if run_mode == 'fresh':
        for img in t1_images:   # one -i per volume, in the order given
            command += ['-i', img['path']]
    else:
        # A previous attempt in this working directory was interrupted: continue it.
        # recon-all refuses to start while its IsRunning.* lock files exist.
        scripts_dir = os.path.join(SUBJECT_DIR, 'scripts')
        for name in os.listdir(scripts_dir) if os.path.isdir(scripts_dir) else []:
            if name.startswith('IsRunning'):
                os.remove(os.path.join(scripts_dir, name))
        add_info_to_product(product_items, "Found an unfinished recon-all in out_dir/output: "
                            "resuming it.", 'info')
    command += ['-all', '-parallel', '-openmp', str(n_threads)]
    if hires:
        command.append('-hires')
    if notal_check:
        command.append('-notal-check')
    if cw256:
        command.append('-cw256')
    if expert_lines:
        with open(EXPERT_PATH, 'w') as f:
            f.write('\n'.join(expert_lines) + '\n')
        command += ['-expert', EXPERT_PATH]

    print(f"Running: {' '.join(command)}", flush=True)
    start = time.time()
    output_tail = deque(maxlen=60)
    last_step = None
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace', bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
            output_tail.append(line.rstrip())
            if '#@#' in line:
                last_step = line.strip()
    elapsed = time.time() - start

    if proc.returncode != 0:
        blob = '\n'.join(output_tail).lower()
        errors = [f"recon-all failed with exit code {proc.returncode}"
                  + (f" during: {last_step}" if last_step else "") + "."]
        if proc.returncode in (137, -9) or 'out of memory' in blob or 'killed' in blob:
            errors.append("The job was probably killed for lack of memory; recon-all needs about "
                          "10 GB with several threads. Lower n_threads or request more memory.")
        if 'talairach' in blob and 'fail' in blob and not notal_check:
            errors.append("The Talairach alignment check failed. If the T1 is well oriented, "
                          "rerun with 'notal_check' set.")
        if 'license' in blob:
            errors.append("FreeSurfer reported a license problem; check the compute resource's "
                          "FS_LICENSE / FREESURFER_LICENSE.")
        if 'fov' in blob and not cw256:
            errors.append("recon-all mentioned the field of view; for volumes larger than 256 mm "
                          "try 'cw256'.")
        if n_t1 > 1 and last_step and 'motioncor' in last_step.lower():
            errors.append(f"recon-all stopped while registering and averaging the {n_t1} T1 volumes "
                          "(MotionCor). Check that they are repeated acquisitions of the same "
                          "sequence with the same matrix and voxel size, or run them one at a time.")
        errors.append("Last recon-all output:\n" + '\n'.join(list(output_tail)[-15:]))
        _fail(*errors)

# --- Check that the subject directory is complete --------------------------------
missing = [p for p in REQUIRED_FILES
           if not os.path.isfile(os.path.join(SUBJECT_DIR, p)) or os.path.getsize(os.path.join(SUBJECT_DIR, p)) == 0]
if missing:
    _fail(f"recon-all ended but {len(missing)} expected file(s) are missing or empty in out_dir/output: "
          + ', '.join(missing[:12]) + (' ...' if len(missing) > 12 else ''))
if not os.path.isfile(DONE_PATH) or not any('finished without error' in l for l in _tail(LOG_PATH, 30)):
    _fail("recon-all did not report 'finished without error' in scripts/recon-all.log.")
try:
    for hemi in ('lh', 'rh'):
        vertices, _faces = nib.freesurfer.read_geometry(os.path.join(SUBJECT_DIR, 'surf', f'{hemi}.white'))
        if len(vertices) < 3:
            raise ValueError(f"{hemi}.white has no vertices")
    nib.load(os.path.join(SUBJECT_DIR, 'mri', 'T1.mgz')).header.get_data_shape()
except Exception as exc:
    _fail(f"The recon-all output could not be read back: {exc}")

if command is not None:
    add_info_to_product(product_items, f"Command: {' '.join(command)}", 'info')
add_info_to_product(product_items, f"FreeSurfer {fs_version}; {n_threads} thread(s).", 'info')
if command is not None:
    add_info_to_product(product_items, f"recon-all finished without error in {_duration(elapsed)}.", 'success')

# --- QC figures: white and pial surfaces over the T1 ---------------------------------
qc_figures = []
try:
    os.makedirs(os.path.join(SUBJECT_DIR, 'bem'), exist_ok=True)   # plot_bem requires it; make-bem fills it
    for orientation in QC_ORIENTATIONS:
        fig = mne.viz.plot_bem(subject=SUBJECT, subjects_dir=SUBJECTS_DIR, orientation=orientation,
                               brain_surfaces=('white', 'pial'), show=False)
        figure_path = os.path.join('out_figs', f'{orientation}.png')
        fig.savefig(figure_path, dpi=60)
        plt.close(fig)
        qc_figures.append((orientation, figure_path))
except Exception as exc:
    add_info_to_product(product_items, f"QC figures could not be generated: {exc}", 'warning')

embedded = 0
for orientation, figure_path in qc_figures:
    embedded += os.path.getsize(figure_path) * 4 // 3
    if embedded > MAX_FIGURES_BASE64:
        add_info_to_product(product_items, "Further QC figures are in out_figs/ and out_report/index.html "
                            "(product.json size limit).", 'info')
        break
    add_image_to_product(product_items, f"White and pial surfaces on the T1 ({orientation})",
                         filepath=figure_path)

# --- Report ------------------------------------------------------------------------
try:
    report = mne.Report(title='FreeSurfer recon-all', verbose=False)
    rows = [('Input T1' if n_t1 == 1 else f'Input T1 {index} of {n_t1}',
             f"{img['name']}: {_geometry(img)}")
            for index, img in enumerate(t1_images, start=1)]
    rows += [('hires / notal_check / cw256', f"{hires} / {notal_check} / {cw256}"),
            ('Threads', str(n_threads)),
            ('FreeSurfer', fs_version),
            ('recon-all', f"finished in {_duration(elapsed)}" if command is not None else 'already finished'),
            ('Command', ' '.join(command) if command is not None else '-')]
    table = ''.join(f"<tr><th style='text-align:left;padding-right:1em'>{html.escape(k)}</th>"
                    f"<td>{html.escape(v)}</td></tr>" for k, v in rows)
    report.add_html(f"<table>{table}</table>", title='Parameters')
    for orientation, figure_path in qc_figures:
        report.add_image(figure_path, title=f"White and pial surfaces ({orientation})",
                         caption='Surfaces from recon-all drawn on the T1; check that they follow '
                                 'the grey/white and pial boundaries.')
    log_excerpt = '\n'.join(_tail(LOG_PATH, 30))
    report.add_html(f'<pre>{html.escape(log_excerpt)}</pre>'
                    '<a href="html/recon-all-tail.txt">Download log excerpt</a>',
                    title='End of scripts/recon-all.log')
    report.save(os.path.join('out_report', 'index.html'), overwrite=True, open_browser=False)
    ensure_output_dirs(os.path.join('out_report', 'html'))
    with open(os.path.join('out_report', 'html', 'recon-all-tail.txt'), 'w', encoding='utf-8') as log_file:
        log_file.write(log_excerpt + '\n')
except Exception as exc:
    add_info_to_product(product_items, f"The HTML report could not be generated: {exc}", 'warning')

# Create product.json
create_product_json(product_items)
