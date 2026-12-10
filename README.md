<h1 align="center">FreeSurfer recon-all for M/EEG Head Models</h1>

<p align="center">
  Runs FreeSurfer recon-all on one or more T1-weighted MRI volumes to produce the cortical surfaces and segmentations that MEG/EEG source modelling is built on.
</p>

<p align="center">
  <a href="https://github.com/brainlife/abcd-spec"><img src="https://img.shields.io/badge/ABCD_Spec-v1.1-green.svg" alt="ABCD Spec v1.1"></a>
  <a href="https://brainlife.io/app/6b0fff2621afaf055e019969"><img src="https://img.shields.io/badge/Brainlife-app--freesurfer--MEEG-blue.svg" alt="Run on brainlife.io"></a>
  <a href="license.txt"><img src="https://img.shields.io/badge/License-AGPL--3.0-lightgrey.svg" alt="License"></a>
</p>

## At a glance

<!-- brainlife-app:begin (generated from the App manifest; edit the manifest, not this block) -->

> **Runs FreeSurfer recon-all on one or more T1-weighted MRI volumes to produce the cortical surfaces and segmentations that MEG/EEG source modelling is built on.**

Runs FreeSurfer's cortical reconstruction (`recon-all -all -parallel -openmp N`) on one T1-weighted MRI, or on several repeated acquisitions that `recon-all` registers to each other and averages into a single subject, and produces the FreeSurfer subject directory, always named `output`, that MNE-Python source modelling reads: skull-stripped brain, white, pial, inflated and spherical surfaces, the automatic subcortical segmentation (`aseg`) and the Desikan-Killiany cortical parcellation (`aparc`). The app validates the input and the configuration before the long run starts, resumes an interrupted run found in its working directory, checks afterwards that every file the downstream MNE apps read is present, and draws the white and pial surfaces over the T1 with `mne.viz.plot_bem` so a bad reconstruction is visible at a glance. It also writes an MNE Report and a `product.json` (input summary, warnings, timing, figures). Use it first in the source-modelling chain, before `make-bem` and `coreg`; it needs at least one T1-weighted volume and a FreeSurfer license provided by the compute resource, and a run takes several hours.

| | |
|---|---|
| **Inputs** | `neuro/anat/t1w` |
| **Outputs** | `neuro/freesurfer` · `generic/image/png` · `report/html` |
| **Container** | `brainlifemeeg/mne-freesurfer:1.12.1-7.4.1-r1` |
| **Resources** | 8 CPUs · 16 GB memory · 24 h walltime |
| **Requires** | `FS_LICENSE` (path to a FreeSurfer license file) or `FREESURFER_LICENSE` (the license text), set in the compute resource environment |
| **Run it** | [brainlife.io/app/6b0fff2621afaf055e019969](https://brainlife.io/app/6b0fff2621afaf055e019969) |

#### Inputs

| Input | Datatype | Required | Description |
|---|---|---|---|
| `t1` | `neuro/anat/t1w` | yes | One or more T1-weighted anatomical MRI volumes, each a 3D file (`.nii.gz` on brainlife.io; `.nii`, `.mgz` and `.mgh` also work locally). With several volumes (any number, for example repeated runs of the same sequence) `recon-all` registers and averages them into one subject; they must share one matrix size and voxel size, otherwise the app stops with an error before `recon-all` starts. |

#### Outputs

| Output | Datatype | Description |
|---|---|---|
| `out_dir` | `neuro/freesurfer` | FreeSurfer subject directory `out_dir/output/` (`mri/`, `surf/`, `label/`, `stats/`, `scripts/`, ...). |
| `out_figs` | `generic/image/png` | White and pial surfaces on the T1 (`coronal.png`, `axial.png`, `sagittal.png`). |
| `out_report` | `report/html` | MNE Report with the parameters, the figures and the end of `scripts/recon-all.log` (`report.html`). |

<details>
<summary><b>Parameters</b> (5)</summary>

| Parameter | Type | Default | Description |
|---|---|---|---|
| `hires` | boolean | `false` | Pass `-hires` to `recon-all` for sub-millimetre surfaces. Leave it off for M/EEG: voxels finer than 1 mm are resampled to 1 mm, which is plenty for head models, and `hires` makes the run much longer. |
| `notal_check` | boolean | `false` | Pass `-notal-check`, which skips FreeSurfer's automatic detection of a failed Talairach alignment. Use it only when `recon-all` stops with "Talairach failed" on an image that is correctly oriented. |
| `cw256` | boolean | `false` | Pass `-cw256`, which conforms the volume to 256^3. Needed for images with a field of view larger than 256 mm (typical of full-head or neck-inclusive acquisitions); the app warns when the field of view exceeds 256 mm. |
| `n_threads` | number | CPUs allocated to the job (8 on brainlife.io) | Threads for `recon-all` (`-parallel -openmp N`), a positive integer from 1 to 256. Blank (`None`) uses `SLURM_CPUS_PER_TASK`, or the CPUs available to the process when that is not set. |
| `expert` | string | `null` | Advanced. [recon-all expert options](https://surfer.nmr.mgh.harvard.edu/fswiki/recon-all#ExpertOptionsFile), one `command options` per line (for example `mris_inflate -n 15`). Blank (`None`) adds no expert options. |

</details>

<!-- brainlife-app:end -->

## Running the App

### On brainlife.io

1. Open the App at [brainlife.io/app/6b0fff2621afaf055e019969](https://brainlife.io/app/6b0fff2621afaf055e019969).
2. Select the input `t1`: one or more `neuro/anat/t1w` datasets from your project. To build the head model from repeated runs of the same T1-weighted sequence, select them all; `recon-all` registers and averages them into one subject.
3. Keep the defaults, unless the notes under Configuration Parameters apply to your image (`hires`, `notal_check`, `cw256`).
4. Press **Execute**. `recon-all` takes several hours; follow it in the task log, where the `#@#` lines name the step being run.
5. The FreeSurfer subject directory (`out_dir/output`, datatype `neuro/freesurfer`), the three figures and the HTML report (`report.html`) are saved to your project. Open the figures and check that the green contours follow the grey/white and pial boundaries.
6. Use the `neuro/freesurfer` dataset as the `freesurfer` input of `make-bem`, `coreg`, `source-space` and the other source-modelling apps.

### Locally

You need Singularity/Apptainer, which pulls the image `brainlifemeeg/mne-freesurfer:1.12.1-7.4.1-r1` named in `main`, and a FreeSurfer license (free, see https://surfer.nmr.mgh.harvard.edu/registration.html).

1. Clone the App with its `brainlife_utils` submodule:

   ```bash
   git clone --recurse-submodules --branch v1.0 https://github.com/BrainlifeMEEG/freesurfer-MEEG.git
   cd freesurfer-MEEG
   ```

2. Create a `config.json` with the input path (a list for several volumes, or a single path string for one) and the parameters:

   ```bash
   cat > config.json <<'EOF'
   {
       "t1": ["/path/to/sub-01_run-01_T1w.nii.gz", "/path/to/sub-01_run-02_T1w.nii.gz"],
       "hires": false,
       "notal_check": false,
       "cw256": false,
       "n_threads": null,
       "expert": null
   }
   EOF
   ```

3. Point the App at your FreeSurfer license (a file path in `FS_LICENSE`, or the license text in `FREESURFER_LICENSE`); `main` copies it into the job, binds it into the container and deletes the copy at the end:

   ```bash
   export FS_LICENSE=/path/to/license.txt
   ```

4. Run the App:

   ```bash
   ./main
   ```

   The results are written to `out_dir/`, `out_figs/` and `out_report/`, and `product.json` is written to the current directory.

## Configuration Parameters

The input is the config key `t1`: the path of a T1-weighted image (`.nii`, `.nii.gz`, `.mgz` or `.mgh`), or a list of such paths, which is what brainlife.io writes when several datasets are selected. Every file must be a single 3D volume; a missing, blank or empty `t1`, a file that cannot be read, or the same file listed twice stops the App with an error message in `product.json`. The other keys are optional: an absent key takes the default below, and `load_config()` converts blank strings to `None` before use. The `config.json` shipped with the App holds example values, not defaults. The booleans also accept the strings `"true"` and `"false"`; a blank value means `false`.

| key | type | default | description |
|---|---|---|---|
| `hires` | boolean | `false` | Pass `-hires` to `recon-all` for sub-millimetre surfaces. Leave it off for M/EEG: voxels finer than 1 mm are resampled to 1 mm, which is plenty for head models, and `hires` makes the run much longer. |
| `notal_check` | boolean | `false` | Pass `-notal-check`, which skips FreeSurfer's automatic detection of a failed Talairach alignment. Use it only when `recon-all` stops with "Talairach failed" on an image that is correctly oriented. |
| `cw256` | boolean | `false` | Pass `-cw256`, which conforms the volume to 256^3. Needed for images with a field of view larger than 256 mm (typical of full-head or neck-inclusive acquisitions); the app warns when the field of view exceeds 256 mm. |
| `n_threads` | number | CPUs allocated to the job (8 on brainlife.io) | Threads for `recon-all` (`-parallel -openmp N`), a positive integer from 1 to 256. Blank (`None`) uses `SLURM_CPUS_PER_TASK`, or the CPUs available to the process when that is not set. The app warns when the value exceeds the CPUs available to the job. |
| `expert` | string | `null` | Advanced. [recon-all expert options](https://surfer.nmr.mgh.harvard.edu/fswiki/recon-all#ExpertOptionsFile), one `command options` per line (for example `mris_inflate -n 15`); empty lines and lines starting with `#` are ignored. Lines may not contain shell metacharacters (semicolon, ampersand, pipe, backtick, dollar sign, angle brackets, parentheses, braces, backslash). Blank (`None`) adds no expert options. |

## Local Testing

The tests use synthetic data and a stand-in `recon-all`; they need neither FreeSurfer nor a license.

```bash
python3 -m pytest tests
```

## Technical Details

- **Image**: `docker://brainlifemeeg/mne-freesurfer:1.12.1-7.4.1-r1` (FreeSurfer 7.4.1 and MNE-Python 1.12.1, see `docker-mne-freesurfer/` in the app suite).
- **Resources** requested by `main`: 8 CPUs, 16 GB of memory, 24 h. `recon-all` needs roughly 10 GB with several threads; a run killed for lack of memory is reported as such.
- **Run time**: on 8 CPUs, `recon-all` took between 2 h 40 min and 3 h in tests on 1 mm T1-weighted images. The first run on a compute resource also downloads the 8 GB image, which can add up to an hour.
- **FreeSurfer license**: `main` copies the license from the compute resource (`FS_LICENSE` file or `FREESURFER_LICENSE` text) into the job, binds it into the container, and deletes the copy at the end. Job tracing is switched off while it is handled so the license text never appears in the log.
- **Several T1 volumes**: each path becomes one `-i` option of `recon-all`, in the order given. FreeSurfer imports them as `mri/orig/001.mgz`, `002.mgz`, ..., then registers them to each other (motion correction) and averages them into a single volume, so the head model comes from all the runs together. They must be repeated acquisitions of the same sequence on one grid: `recon-all` can only average volumes with an identical matrix size and voxel size (its `mri_robust_template` step otherwise stops with "different voxel sizes"). The app checks this before starting and, if the volumes differ, stops with an error in `product.json` that lists each volume's matrix size and voxel size. It does not resample or repair input files; if volumes that should match do not, check how they were converted to NIfTI.
- **Resuming**: if the working directory already holds an unfinished `out_dir/output` (an interrupted run) in which every T1 volume was imported, `recon-all` continues from where it stopped (leftover `IsRunning.*` lock files are removed first); if the import itself was interrupted, or the number of inputs differs, it starts again from the inputs. If the run had already finished, `recon-all` is skipped and only the checks and figures are redone. A job killed by its time limit normally restarts in a fresh directory.
- **Checks after the run**: `recon-all` must report "finished without error", and `mri/{orig,T1,brain,brainmask,aseg,aparc+aseg}.mgz`, `mri/transforms/talairach.xfm`, `surf/{lh,rh}.{white,pial,inflated,sphere,sphere.reg}` and `label/{lh,rh}.aparc.annot` must exist and be non-empty; `surf/{lh,rh}.white` and `mri/T1.mgz` are also read back. A missing file ends the app with an error in `product.json`.
- **Failures**: every error is written both to the job's error log (`.err`, standard error) and to `product.json`. The error gives the exit code, the `recon-all` step that was running, hints for the usual causes (memory, Talairach check, license, field of view) and the last lines of output.
- **Figures**: `mne.viz.plot_bem` draws the white and pial surfaces on 12 evenly spaced slices per orientation. They are embedded in `product.json` up to a size limit; all of them are always in `out_figs/` and `out_report/report.html`.
- **Output size**: a complete subject directory is a few hundred MB.

## Limitations

- Only T1-weighted volumes are accepted. Additional T2/FLAIR images (`-T2pial`) are not exposed, and the volumes are always averaged into one subject: it does not run one reconstruction per volume, and volumes on different grids are refused rather than resampled.
- The hippocampal-subfield, thalamic-nuclei and brainstem segmentations, and `qatools`, are not available: they need the MATLAB Runtime, which is not part of the lean FreeSurfer image.
- Only the Desikan-Killiany parcellation is guaranteed here; others (`aparc.a2009s`, DKT) are produced by `recon-all` but not checked.
- The surfaces come from an automatic pipeline. Inspect them (figures and report) before building a head model, especially for images with poor contrast, strong bias fields or neck/shoulder signal.
- It does not build the BEM surfaces or the scalp surface: the `make-bem` and `coreg` apps create them from this output.

## Pipeline Position

T1-weighted MRI -> **this app** -> `make-bem` (BEM surfaces and solution) -> `coreg` (MRI/head coregistration) -> `source-space` -> `forward` -> `inverse-operator` -> `source-estimate` / `label-timecourse`.

## Citing

If you use this App, please cite it, the software it builds on and brainlife.io:

- FreeSurfer recon-all for M/EEG Head Models. brainlife.io App. [brainlife.io/app/6b0fff2621afaf055e019969](https://brainlife.io/app/6b0fff2621afaf055e019969)
- Gramfort A, et al. MEG and EEG data analysis with MNE-Python. Front Neurosci 7(267):1-13 (2013). [doi:10.3389/fnins.2013.00267](https://doi.org/10.3389/fnins.2013.00267)
- Fischl. FreeSurfer. *NeuroImage* 62:774-781 (2012). [doi:10.1016/j.neuroimage.2012.01.021](https://doi.org/10.1016/j.neuroimage.2012.01.021)
- Dale AM, Fischl B, Sereno MI. Cortical surface-based analysis. I. Segmentation and surface reconstruction. *NeuroImage* 9:179-194 (1999). [doi:10.1006/nimg.1998.0395](https://doi.org/10.1006/nimg.1998.0395)
- Fischl B, Sereno MI, Dale AM. Cortical surface-based analysis. II: Inflation, flattening, and a surface-based coordinate system. *NeuroImage* 9:195-207 (1999). [doi:10.1006/nimg.1998.0396](https://doi.org/10.1006/nimg.1998.0396)
- Hayashi S, Caron BA, Heinsfeld AS, et al. brainlife.io: a decentralized and open-source cloud platform to support neuroscience research. *Nature Methods* 21:809–813 (2024). [doi:10.1038/s41592-024-02237-2](https://doi.org/10.1038/s41592-024-02237-2)
- Avesani P, McPherson B, Hayashi S, et al. The open diffusion data derivatives, brain data upcycling via integrated publishing of derivatives and reproducible open cloud services. *Scientific Data* 6:69 (2019). [doi:10.1038/s41597-019-0073-y](https://doi.org/10.1038/s41597-019-0073-y)

## Authors

- Maximilien Chaumon (https://github.com/dnacombo)

## Funding

[![Wellcome-226486/Z/22/Z](https://img.shields.io/badge/Wellcome-226486%2FZ%2F22%2FZ-purple.svg)](https://wellcome.org/)
[![NIH-NINDS-U24NS140384](https://img.shields.io/badge/NIH_NINDS-U24NS140384-green.svg)](https://reporter.nih.gov/project-details/11261037)
[![NIH-NINDS-UM1NS132207](https://img.shields.io/badge/NIH_NINDS-UM1NS132207-green.svg)](https://reporter.nih.gov/project-details/11411328)
[![NIH-NIBIB-R01EB029272](https://img.shields.io/badge/NIH_NIBIB-R01EB029272-green.svg)](https://reporter.nih.gov/project-details/10262925)
[![NIH-NIBIB-R01EB030896](https://img.shields.io/badge/NIH_NIBIB-R01EB030896-green.svg)](https://reporter.nih.gov/project-details/10428625)
[![NIH-NIMH-R01MH126699](https://img.shields.io/badge/NIH_NIMH-R01MH126699-green.svg)](https://reporter.nih.gov/project-details/10460628)
[![NIH-NIDCD-R01DC020088](https://img.shields.io/badge/NIH_NIDCD-R01DC020088-green.svg)](https://reporter.nih.gov/project-details/11140284)
[![NSF-BCS-1734853](https://img.shields.io/badge/NSF_BCS-1734853-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1734853)
[![NSF-BCS-2203524](https://img.shields.io/badge/NSF_BCS-2203524-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2203524)
[![NSF-IIS-1636893](https://img.shields.io/badge/NSF_IIS-1636893-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1636893)
[![NSF-OAC-2148729](https://img.shields.io/badge/NSF_OAC-2148729-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2148729)
[![NSF-IIS-1912270](https://img.shields.io/badge/NSF_IIS-1912270-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1912270)
[![NSF-IIS-2148700](https://img.shields.io/badge/NSF_IIS-2148700-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2148700)
[![NSF-OAC-1916518](https://img.shields.io/badge/NSF_OAC-1916518-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1916518)
[![ANR-20-NEUC-0004](https://img.shields.io/badge/ANR-20--NEUC--0004-orange.svg)](https://anr.fr/Project-ANR-20-NEUC-0004/)

<sub>brainlife.io, which runs this App, is publicly funded by Wellcome, the U.S. National Institutes of Health and the U.S. National Science Foundation; acknowledging that support helps keep it running. These Apps were also supported by the French Agence Nationale de la Recherche (ANR-20-NEUC-0004).</sub>

## License

Copyright (c) 2026 MEEG Brainlife team. Licensed under AGPL-3.0, see [license.txt](license.txt).
