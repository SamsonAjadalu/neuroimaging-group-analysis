# Neuroimaging Group Analysis

Fit adjusted linear models to numeric CSV variables, atlas ROI means, or
masked voxels from subject-level 3D NIfTI maps. Any combination runs from one
configuration and uses one shared predictor design.

## Install and run

Run `bash setup.sh` for the full environment. For CSV-only work, the core
dependencies are `numpy pandas patsy scipy statsmodels tqdm`. Add `nibabel`
for imaging, and `nilearn` for voxelwise fitting. Python 3.10 or newer is
required.

Copy [config.example.txt](config.example.txt), edit the settings, and run:

```bash
.venv/bin/python run_analysis.py my_analysis.txt
```

Paths may be absolute or relative to the config file. Choose a new output
directory for each run. Timestamped milestones and progress go to stderr;
redirect both streams with `> run.log 2>&1` for a log.

## Select outcomes

Each nonempty entry in `[outcomes]` enables its branch:

| Setting | Outcomes |
| --- | --- |
| `variables` | Comma-separated numeric columns in the source CSV, selected by exact names or `*` patterns |
| `roi_atlas` | Mean image values for every nonzero integer atlas label, identified by `ROI_ID` |
| `voxelwise_mask` | Image values at voxels inside a binary 0/1 mask |

For example, `variables = lh_*_thickness, rh_*_thickness` selects matching
columns from each hemisphere in CSV header order within each pattern. An exact
column name takes precedence. Patterns that match nothing, duplicate selections,
and selections that include a predictor or the subject ID are errors. The
summary records the resolved column names.

Keep only the desired outcomes. For variables-only runs, omit `[images]`.
Imaging runs require an `image_pattern` with `{subject}` and exactly one
matching 3D image per eligible subject. Only the requested atlas or mask is
loaded. When both imaging branches run, each subject image is read once for
both outcomes. Images, atlas, and mask must share shape, affine, and voxel
sizes. Subject images are not resampled.

The source CSV has one nonblank, unique subject ID per row. The runner preserves
ID text and row order. Use `[model] missing_predictors = drop` to exclude rows
missing a selected predictor or covariate; the default is `error`. Filtering
happens before image resolution, and the exclusions are recorded in
`cohort_filter.log`. Missing or invalid images for eligible subjects stop an
imaging run.

CSV outcomes use available observations separately for each variable. The
shared design is subset by the matching subject IDs, without changing design
columns or reference levels. Blank values and `NA`, `N/A`, `NaN`, and
`null` are recognized as missing; zeros are retained. Unexpected text or
infinite values in numeric fields are errors. Outcomes without an estimable
test remain in the results with blank statistics and a reason in the summary.

## Define the model

```ini
[model]
primary_predictors = Group, Exposure, Group_x_Exposure
covariates = Age, Sex
missing_predictors = drop

[references]
Group = control
Exposure = no
Group_x_Exposure = baseline
Sex = female
```

Use `primary_predictors` for one or several effects. Continuous columns are
numeric; categorical columns require a reference level. All listed terms enter
one model with an intercept. For a group-by-binary interaction, supply a
prepared interaction column with one level for each nonreference group with
exposure and a shared reference label for the remaining rows. Include both
main effects. The runner uses the supplied columns rather than deriving
interactions.

A one-column primary predictor produces a two-sided coefficient t-test. A
predictor with multiple columns produces a joint F-test plus a two-sided t-test
for each coefficient. Adjustment covariates are in the fit but are not exported
as tests. Variables and ROI means share the Statsmodels OLS engine, fitting once
per outcome; masked voxels use one Nilearn OLS fit for all contrasts. Set
`primary_predictors = intercept` with no covariates or references for a
two-sided one-sample test of the mean against zero.

## Thresholds and results

Use `[statistics]` for shared settings and `[variable_statistics]`,
`[roi_statistics]`, or `[voxelwise_statistics]` to override individual
settings. Thresholds are optional. With `multiple_comparisons = none` (the
default), q-value outputs are omitted. With `fdr_bh`, each coefficient and
each omnibus test has a separate BH-FDR family within each branch, across its
tested variables, ROIs, or voxels. Families are never pooled across branches.
Use `p_threshold` for raw-p flags or masks and `q_threshold` for FDR flags or
masks. Coefficient confidence intervals are pointwise 95% intervals.

```text
<output>/
├── analysis_summary.txt
├── cohort_filter.log
├── design_matrix.csv
├── roi_features.csv                 # ROI branch only
├── variables/<predictor>/           # CSV outcome statistics
├── roi/<predictor>/                 # Atlas ROI statistics
└── voxelwise/<predictor>/           # Masked NIfTI maps
```

Single-column tests use `variable_results.csv` or `roi_results.csv`.
Multi-column tests use `omnibus_F_results.csv` and a named CSV per coefficient.
Variable tables include `outcome_name`, sample size, and residual degrees of
freedom. ROI tables use the original numeric atlas label without anatomical
name mapping. To customize the ROI beta header, set
`[roi_statistics] coefficient_header`, for example `beta_Group`.

Voxelwise omnibus maps are in `omnibus_F/`. Coefficient folders use
`level_vs_reference/` by default for multi-column predictors. Set
`[coefficient_folders.<predictor>]` to map individual levels to custom names
for both the CSV files and map folders. Maps preserve the mask geometry; outside
valid voxels, p and q maps are one and other maps are zero.

The summary lists reference levels, design diagnostics, planned and tested
outcomes per family, and the design columns behind each named test. Optional
`[roi_contrast_notes]` entries add predictor-specific interpretation.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```
