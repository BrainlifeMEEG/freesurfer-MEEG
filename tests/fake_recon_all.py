"""Stand-in for FreeSurfer's recon-all, used by the tests.

It builds a tiny synthetic FreeSurfer subject (a 64 mm cube volume and two
icosahedral "surfaces") and records how it was called. Behaviour is chosen with
the FAKE_RECONALL_MODE environment variable:

    ok              write the subject directory and finish without error (default)
    fail            stop with exit code 1 after a Talairach failure message
    fail_motioncor  stop with exit code 1 while registering and averaging the inputs
    incomplete      exit 0 but write only part of the subject directory
"""

import json
import os
import sys

import nibabel as nib
import numpy as np

args = sys.argv[1:]
subject = args[args.index('-s') + 1]
sdir = os.path.join(os.environ['SUBJECTS_DIR'], subject)
mode = os.environ.get('FAKE_RECONALL_MODE', 'ok')

# recon-all creates this standard subject skeleton up front (including the empty bem/).
for sub in ('mri/orig', 'mri/transforms', 'surf', 'label', 'scripts', 'bem', 'src', 'stats', 'tmp', 'touch'):
    os.makedirs(os.path.join(sdir, sub), exist_ok=True)
scripts = os.path.join(sdir, 'scripts')

with open(os.path.join(scripts, 'calls.jsonl'), 'a') as f:
    f.write(json.dumps({'args': args, 'omp': os.environ.get('OMP_NUM_THREADS'),
                        'license': os.environ.get('FS_LICENSE')}) + '\n')

if any(name.startswith('IsRunning') for name in os.listdir(scripts)):
    print('ERROR: it appears that recon-all is already running')
    sys.exit(1)

# Like recon-all, import every "-i" volume as mri/orig/001.mgz, 002.mgz, ... (a resumed run has
# no -i and keeps what is already there). The "orig" volumes mark a subject as importable / resumable.
volume = nib.freesurfer.MGHImage(
    np.ones((64, 64, 64), dtype=np.uint8) * 100,
    np.array([[-1, 0, 0, 32], [0, 0, 1, -32], [0, -1, 0, 32], [0, 0, 0, 1]], float))
inputs = [args[i + 1] for i, a in enumerate(args) if a == '-i']
for path in inputs:
    if not os.path.isfile(path):
        print(f'ERROR: cannot find input volume {path}')
        sys.exit(1)
for n, _ in enumerate(inputs or [None], start=1):
    nib.save(volume, os.path.join(sdir, 'mri', 'orig', f'{n:03d}.mgz'))
print('#@# MotionCor')
if mode == 'fail_motioncor':
    print('ERROR: mri_robust_template failed')
    sys.exit(1)

if mode == 'fail':
    print('#@# Talairach')
    print('ERROR: Talairach failed!')
    sys.exit(1)

t = (1 + 5 ** 0.5) / 2
verts = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
verts /= np.linalg.norm(verts[0])
faces = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])

for name in ('orig', 'T1', 'brain', 'brainmask', 'aseg', 'aparc+aseg'):
    if mode == 'incomplete' and name != 'T1':
        continue
    nib.save(volume, os.path.join(sdir, 'mri', f'{name}.mgz'))
with open(os.path.join(sdir, 'mri', 'transforms', 'talairach.xfm'), 'w') as f:
    f.write('MNI Transform File\n')

for hemi in ('lh', 'rh'):
    for surf, radius in (('white', 22), ('pial', 28), ('inflated', 40), ('sphere', 100), ('sphere.reg', 100)):
        nib.freesurfer.write_geometry(os.path.join(sdir, 'surf', f'{hemi}.{surf}'), verts * radius, faces)
    with open(os.path.join(sdir, 'label', f'{hemi}.aparc.annot'), 'wb') as f:
        f.write(b'annot')

if mode == 'incomplete':
    sys.exit(0)

with open(os.path.join(scripts, 'recon-all.log'), 'a') as f:
    f.write('#@# Fake step\nrecon-all -s output finished without error at Mon Jan 1 00:00:00 UTC 2024\n')
open(os.path.join(scripts, 'recon-all.done'), 'w').close()
print('recon-all -s output finished without error')
