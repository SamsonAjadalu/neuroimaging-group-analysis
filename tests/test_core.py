from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

from analysis_core import Contrast, Statistics
from group_stats import model_predictors, read_cohort, run_analysis
from prepare_data import prepare_images
from run_analysis import load_config
from scalar_stats import run_scalar_analysis


class OutcomeConfigTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "model.txt"
        self.ids = ["009", "001", "010", "004", "005", "NA"]
        self.source = self.root / "source.csv"
        pd.DataFrame({
            "subject_id": self.ids, "x": [0, 1, 2, 3, 4, 5], "a": [1, 4, 3, 2, 6, 3],
        }).to_csv(self.source, index=False)
        self.shape = (2, 2, 1)
        self.affine = np.eye(4)
        self.save_image("atlas.nii.gz", [1, 7, 0, 7])
        self.save_image("mask.nii.gz", [0, 1, 1, 1])
        for i, subject in enumerate(self.ids):
            self.save_image(f"{subject}.nii.gz", [i ** 2, i % 3, (i - 1) ** 2, i % 2 + i])

    def save_image(self, name, values, *, affine=None, shape=None):
        image = nib.Nifti1Image(
            np.array(values, dtype=np.float32).reshape(shape or self.shape),
            self.affine if affine is None else affine,
        )
        nib.save(image, self.root / name)

    def write_config(self, *, outcomes="variables = a", name="result", model="primary_predictors = x", extra=""):
        self.path.write_text(
            f"[run]\nsource = source.csv\noutput = {name}\nsubject_id_column = subject_id\n\n"
            f"[outcomes]\n{outcomes}\n\n[model]\n{model}\n\n{extra}",
            encoding="utf-8",
        )
        return self.path

    @staticmethod
    def image_config(pattern="{subject}.nii.gz"):
        return f"[images]\nimage_pattern = {pattern}\n"

    def test_all_nonempty_branch_combinations_only_load_requested_images(self):
        options = {
            "variables": "variables = a",
            "roi": "roi_atlas = atlas.nii.gz",
            "voxelwise": "voxelwise_mask = mask.nii.gz",
        }
        for count in range(1, 4):
            for branches in combinations(options, count):
                name = "+".join(branches)
                with self.subTest(branches=branches):
                    config = load_config(self.write_config(
                        outcomes="\n".join(options[branch] for branch in branches),
                        extra=self.image_config() if set(branches) - {"variables"} else "",
                        name=name,
                    ))
                    self.assertEqual(config["branches"], branches)
                    with patch.object(nib, "load", wraps=nib.load) as image_load:
                        result = run_analysis(config)
                    self.assertEqual(result["design"].index.tolist(), self.ids)
                    files = [Path(call.args[0]).name for call in image_load.call_args_list]
                    references = [
                        ref for branch, ref in [("roi", "atlas.nii.gz"), ("voxelwise", "mask.nii.gz")]
                        if branch in branches
                    ]
                    self.assertEqual(files, references + ([f"{sid}.nii.gz" for sid in self.ids] if references else []))
                    self.assertEqual((self.root / name / "roi_features.csv").exists(), "roi" in branches)
                    self.assertFalse((self.root / name / "prepared_data.csv").exists())
                    for branch in options:
                        self.assertEqual((self.root / name / branch).exists(), branch in branches)
        combined = self.root / "variables+roi+voxelwise"
        for branch in options:
            a = self.root / branch / branch
            b = combined / branch
            for path in a.rglob("*"):
                if path.is_file():
                    counterpart = b / path.relative_to(a)
                    if path.name.endswith(".nii.gz"):
                        np.testing.assert_array_equal(nib.load(path).get_fdata(), nib.load(counterpart).get_fdata())
                    else:
                        self.assertEqual(path.read_text(), counterpart.read_text())

    def test_cli_runs_without_imaging_dependencies(self):
        config = self.write_config()
        process = subprocess.run(
            [sys.executable, "-B", "-c", (
                "import sys; sys.modules['nibabel'] = sys.modules['nilearn'] = None; "
                "from run_analysis import main; raise SystemExit(main())"
            ), str(config)],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        table = pd.read_csv(self.root / "result/variables/x/variable_results.csv")
        self.assertEqual(table.N.tolist(), [len(self.ids)])
        self.assertNotIn("q", table)
        self.assertIn("Loading configuration", process.stderr)

    def test_outcome_patterns_expand_in_header_order_and_keep_exact_names(self):
        cohort = pd.read_csv(self.source, dtype=str, keep_default_na=False)
        cohort["lh_second_thickness"] = [0, 2, 1, 3, 5, 4]
        cohort["rh_first_thickness"] = [1, 4, 2, 3, 6, 5]
        cohort["lh_first_thickness"] = [3, 2, 1, 5, 6, 4]
        cohort["literal*name"] = [0, 3, 2, 5, 4, 1]
        cohort["literal_extra_name"] = "not an outcome"
        cohort.to_csv(self.source, index=False)
        config = load_config(self.write_config(
            outcomes="variables = a, lh_*_thickness, rh_*_thickness, literal*name",
        ))
        run_analysis(config)
        result = pd.read_csv(self.root / "result/variables/x/variable_results.csv")
        expected = ["a", "lh_second_thickness", "lh_first_thickness", "rh_first_thickness", "literal*name"]
        self.assertEqual(result.outcome_name.tolist(), expected)
        summary = (self.root / "result/analysis_summary.txt").read_text()
        self.assertIn("Source outcome selectors: a, lh_*_thickness, rh_*_thickness, literal*name", summary)
        self.assertIn("Source outcomes: " + ", ".join(expected), summary)

    def test_outcome_patterns_reject_missing_duplicate_and_reserved_matches(self):
        for selectors, error in (
            ("a, missing_*", "matched no CSV columns"),
            ("a, a*", "selected more than once"),
            ("x*", "includes a model variable"),
            ("subject_*", "includes a model variable or subject ID"),
        ):
            with self.subTest(selectors=selectors), self.assertRaisesRegex(ValueError, error):
                run_analysis(load_config(self.write_config(outcomes=f"variables = {selectors}")))
            self.assertFalse((self.root / "result").exists())

    def test_inherited_settings_and_none_correction(self):
        config = load_config(self.write_config(
            outcomes="variables = a\nvoxelwise_mask = mask.nii.gz",
            extra=self.image_config() + (
                "[statistics]\np_threshold = .05\nq_threshold = .05\nmultiple_comparisons = fdr_bh\n"
                "[variable_statistics]\nmultiple_comparisons = none\n"
                "[voxelwise_statistics]\np_threshold = .001\n"
            ),
        ))
        self.assertEqual(config["settings"]["variables"], Statistics(.05, "none", None))
        self.assertEqual(config["settings"]["voxelwise"], Statistics(.001, "fdr_bh", .05))
        run_analysis(config)
        table = pd.read_csv(self.root / "result/variables/x/variable_results.csv")
        self.assertIn("p_survives_p05", table)
        self.assertNotIn("q", table)
        self.assertTrue((self.root / "result/voxelwise/x/x_uncorrected_p001_mask.nii.gz").is_file())
        self.assertTrue((self.root / "result/voxelwise/x/x_q_fdr.nii.gz").is_file())

    def test_invalid_configurations(self):
        cases = [
            ({"outcomes": ""}, "at least one outcome"),
            ({"outcomes": "variables = a, a"}, "duplicate outcomes"),
            ({"outcomes": "variables = a, x"}, "cannot also be model variables"),
            ({"outcomes": "variables = subject_id"}, "cannot also be model variables"),
            ({"outcomes": "variables = a\nroi_labels = lookup.csv"}, "Unknown keys"),
            ({"outcomes": "voxelwise_mask = mask.nii.gz"}, "must contain {subject}"),
            ({"outcomes": "roi_atlas = atlas.nii.gz", "extra": self.image_config("{bad}.nii.gz")}, "placeholder"),
            ({"extra": "[analysis]\nanalysis = roi"}, "Unknown config section"),
            ({"model": "primary_predictor = x"}, "Unknown keys"),
            ({"model": "primary_predictors = x\nmissing_predictors = ignore"}, "must be error or drop"),
            ({"extra": "[references]\ny = a"}, "configured model variables"),
            ({"extra": "[statistics]\nq_threshold = nan"}, "finite number"),
        ]
        for options, error in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, error):
                load_config(self.write_config(**options))
        for model in ({}, {"primary_predictors": "x,"}, {"primary_predictors": "x, X"},
                      {"primary_predictors": "x", "covariates": "x"},
                      {"primary_predictors": "intercept, x"},
                      {"primary_predictors": "intercept", "covariates": "x"}):
            with self.subTest(model=model), self.assertRaises(ValueError):
                model_predictors(model)

    def test_bad_subject_ids_and_measurements(self):
        for csv, error in (
            ("subject_id,x,a\n001,1,2\n001,2,3\n", "Duplicate subject IDs"),
            ("subject_id,x,a\n,1,2\n", "blank or whitespace-padded"),
            ("subject_id,x,a\n001,1\n", "wrong number of fields"),
            ("subject_id,x,x,a\n001,1,2,3\n", "duplicate column names"),
            ("subject_id,x,a\n001,1,error\n", "Non-numeric values in a"),
            ("subject_id,x,a\n001,1,inf\n", "Infinite values in a"),
        ):
            with self.subTest(csv=csv):
                self.source.write_text(csv)
                with self.assertRaisesRegex(ValueError, error):
                    run_analysis(load_config(self.write_config()))
                self.assertFalse((self.root / "result").exists())

    def test_checks_order_on_both_scalar_and_image_handoff(self):
        config = load_config(self.write_config(outcomes="roi_atlas = atlas.nii.gz", extra=self.image_config()))
        index = read_cohort(self.source, "subject_id", ["x"], ["a"]).index
        design = pd.DataFrame({"Intercept": 1, "x": range(len(index))}, index=index)
        outcomes = pd.DataFrame({"a": range(len(index))}, index=index[::-1])
        with self.assertRaisesRegex(ValueError, "IDs/order"):
            run_scalar_analysis(
                branch="variables", design=design, outcomes=outcomes, contrasts=[Contrast("x", (1,), ("x",))],
                references={}, settings=Statistics(), output_dir=self.root / "result",
            )
        prepared = prepare_images(index, config["images"]["image_pattern"], roi_atlas=self.root / "atlas.nii.gz")
        prepared.subject_ids = prepared.subject_ids[::-1]
        with patch("prepare_data.prepare_images", return_value=prepared), self.assertRaisesRegex(ValueError, "IDs/order"):
            run_analysis(config)
        self.assertFalse((self.root / "result").exists())

    def test_missing_ambiguous_and_shared_image_paths(self):
        config = load_config(self.write_config(outcomes="roi_atlas = atlas.nii.gz", extra=self.image_config()))
        path = self.root / "009.nii.gz"
        path.rename(self.root / "009_original.nii.gz")
        with self.assertRaisesRegex(FileNotFoundError, "No image found for subject '009'"):
            run_analysis(config)
        path.symlink_to(self.root / "001.nii.gz")
        with self.assertRaisesRegex(ValueError, "share the same resolved image"):
            run_analysis(config)
        config["images"]["image_pattern"] = str(self.root / "{subject}*.nii.gz")
        with self.assertRaisesRegex(ValueError, "Multiple images found for subject '009'"):
            run_analysis(config)
        self.assertFalse((self.root / "result").exists())

    def test_bad_images_and_references_fail_before_outputs(self):
        config = load_config(self.write_config(outcomes="voxelwise_mask = mask.nii.gz", extra=self.image_config()))
        shifted = self.affine.copy()
        shifted[0, 3] = 1
        for values, options, error in (
            ([0, 1, 2, 3], {"affine": shifted}, "affine does not match"),
            ([0, 1, 2, 3], {"shape": (1, 2, 2)}, "shape.*does not match"),
            ([0, 1, 2, 3], {"shape": (2, 2, 1, 1)}, "must be 3D"),
            ([0, 1, 2, np.nan], {}, "non-finite voxel values"),
        ):
            with self.subTest(error=error):
                self.save_image("009.nii.gz", values, **options)
                with self.assertRaisesRegex(ValueError, error):
                    run_analysis(config)
        self.save_image("mask.nii.gz", [0, 1, 2, 1])
        with self.assertRaisesRegex(ValueError, "0/1 values"):
            run_analysis(config)
        self.assertFalse((self.root / "result").exists())

    def test_existing_output_does_not_change(self):
        config_path = self.write_config()
        output = self.root / "result"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            run_analysis(load_config(config_path))
        self.assertEqual(list(output.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_text(), "keep")
        link = self.root / "dangling"
        link.symlink_to(self.root / "missing")
        with self.assertRaises(FileExistsError):
            run_analysis(load_config(self.write_config(name="dangling")))
        self.assertFalse((self.root / "missing").exists())

    def test_atlas_labels_and_reference_grids(self):
        config = load_config(self.write_config(
            outcomes="roi_atlas = atlas.nii.gz\nvoxelwise_mask = mask.nii.gz",
            extra=self.image_config(),
        ))
        self.save_image("atlas.nii.gz", [0, 1.5, 7, 7])
        with self.assertRaisesRegex(ValueError, "labels must be integers"):
            run_analysis(config)
        shifted = self.affine.copy()
        shifted[1, 3] = 1
        self.save_image("atlas.nii.gz", [0, 1, 7, 7], affine=shifted)
        with self.assertRaisesRegex(ValueError, "ROI atlas affine does not match voxelwise mask"):
            run_analysis(config)

    def test_constant_voxels_are_outside_the_correction_family(self):
        for i, subject in enumerate(self.ids):
            self.save_image(f"{subject}.nii.gz", [0, 12, (i - 1) ** 2, i % 2 + i])
        config = load_config(self.write_config(
            outcomes="voxelwise_mask = mask.nii.gz",
            extra=self.image_config() + "[statistics]\nmultiple_comparisons = fdr_bh\n",
        ))
        run_analysis(config)
        directory = self.root / "result/voxelwise/x"
        for name in ("x_p.nii.gz", "x_q_fdr.nii.gz"):
            values = nib.load(directory / name).get_fdata().ravel()
            np.testing.assert_array_equal(values[:2], 1)
        self.assertIn("Planned: 3; tested: 2; omitted: 1",
                      (self.root / "result/analysis_summary.txt").read_text())
