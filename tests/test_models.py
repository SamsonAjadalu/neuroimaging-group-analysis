from configparser import ConfigParser
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from group_stats import run_analysis
from run_analysis import load_config
import voxelwise_stats


class SharedModelTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rng = np.random.default_rng(43)
        rows = list(product(("a", "b", "c", "control"), ("no", "yes"), range(4)))
        self.data = pd.DataFrame(rows, columns=["group", "exposure", "rep"])
        self.data["id"] = [f"{i:03}" for i in reversed(range(len(rows)))]
        self.data["age"] = rng.normal(size=len(rows))
        self.data["score"] = rng.normal(size=len(rows))
        self.data["interaction"] = [
            group if group != "control" and exposure == "yes" else "none"
            for group, exposure, _ in rows
        ]
        self.group = np.column_stack([self.data.group == level for level in ("a", "b", "c")])
        self.exposure = (self.data.exposure == "yes").to_numpy()
        self.interaction = self.group * self.exposure[:, None]
        self.ones = np.ones(len(rows))
        self.y = rng.normal(size=(len(rows), 6))
        self.y += np.column_stack((self.group, self.interaction)) @ np.diag([2, -2, 1, -2, 2, 1])
        self.y += self.data.age.to_numpy()[:, None] * 0.4 + self.exposure[:, None] * 0.6
        self.roi_y = self.y.astype(np.float32).reshape(len(rows), 3, 2).mean(axis=2, dtype=np.float64)
        self.variable_y = (self.y[:, 2] + 0.4 * self.y[:, 4])
        self.data["measure.A"] = self.variable_y
        self.data["ROI_-3"] = self.y[:, 0]  # A CSV variable even though its name matches an atlas feature.
        self.affine = np.diag([2., 2., 2., 1.])
        self.shape = (2, 2, 2)
        self.mask = np.array([True, True, False, True, True, True, False, True])
        self.labels = [-3, 2, 9]
        atlas = np.zeros(8, dtype=np.int16)
        atlas[self.mask] = np.repeat(self.labels, 2)
        nib.save(nib.Nifti1Image(atlas.reshape(self.shape), self.affine), self.root / "atlas.nii.gz")
        nib.save(nib.Nifti1Image(self.mask.astype(np.uint8).reshape(self.shape), self.affine),
                 self.root / "mask.nii.gz")
        (self.root / "images").mkdir()
        for subject, y in zip(self.data.id, self.y, strict=True):
            values = np.zeros(8)
            values[self.mask] = y
            nib.save(nib.Nifti1Image(values.reshape(self.shape), self.affine),
                     self.root / f"images/{subject}.nii.gz")

    def config(self, model, references=None, *, branches=("roi",), name="out", extra=None):
        self.data.to_csv(self.root / "source.csv", index=False)
        parser = ConfigParser(interpolation=None)
        parser.optionxform = str
        outcomes = {
            "variables": "measure.A, ROI_-3",
            "roi": "atlas.nii.gz",
            "voxelwise": "mask.nii.gz",
        }
        keys = {"variables": "variables", "roi": "roi_atlas", "voxelwise": "voxelwise_mask"}
        parser.read_dict({
            "run": {"source": "source.csv", "output": name, "subject_id_column": "id"},
            "outcomes": {keys[branch]: outcomes[branch] for branch in branches},
            "model": model,
            "references": references or {},
            "statistics": {"p_threshold": ".05", "multiple_comparisons": "fdr_bh", "q_threshold": ".05"},
            **({"images": {"image_pattern": "images/{subject}.nii.gz"}} if set(branches) - {"variables"} else {}),
            **(extra or {}),
        })
        path = self.root / "model.txt"
        with path.open("w") as stream:
            parser.write(stream)
        return load_config(path)

    def check_coefficients(self, table, fits, index, header):
        expected = np.array([
            [fit.params[index], fit.bse[index], fit.tvalues[index], fit.pvalues[index], *fit.conf_int()[index]]
            for fit in fits
        ])
        np.testing.assert_allclose(table[[header, "SE", "t", "p", "CI_low", "CI_high"]], expected)
        q = multipletests(expected[:, 3], method="fdr_bh")[1]
        np.testing.assert_allclose(table["q"], q)
        np.testing.assert_array_equal(table["FDR_survives_q05"], q < .05)
        np.testing.assert_array_equal(table["p_survives_p05"], expected[:, 3] < .05)

    def check_maps(self, folder, name, expected):
        def load(suffix, outside):
            image = nib.load(folder / f"{name}_{suffix}.nii.gz")
            self.assertEqual(image.shape, self.shape)
            np.testing.assert_array_equal(image.affine, self.affine)
            values = image.get_fdata().ravel()
            np.testing.assert_array_equal(values[~self.mask], outside)
            return values[self.mask]

        for suffix, values in expected.items():
            np.testing.assert_allclose(load(suffix, 1 if suffix == "p" else 0), values, rtol=1e-6, atol=1e-10)
        q = multipletests(expected["p"], method="fdr_bh")[1]
        np.testing.assert_allclose(load("q_fdr", 1), q, rtol=1e-6, atol=1e-10)
        np.testing.assert_array_equal(load("fdr_q05_mask", 0), q < .05)
        np.testing.assert_array_equal(load("uncorrected_p05_mask", 0), np.asarray(expected["p"]) < .05)

    def test_single_continuous_and_intercept(self):
        for name, x, idx in (
            ("age", np.column_stack((self.ones, self.data.age)), 1),
            ("intercept", self.ones[:, None], 0),
        ):
            with self.subTest(name=name):
                config = self.config({"primary_predictors": name}, branches=("roi", "voxelwise"), name=name)
                run_analysis(config)
                roi = pd.read_csv(self.root / name / "roi" / name / "roi_results.csv")
                self.check_coefficients(roi, [sm.OLS(y, x).fit() for y in self.roi_y.T], idx, f"beta_{name}")
                fits = [sm.OLS(y, x).fit() for y in self.y.T]
                self.check_maps(self.root / name / "voxelwise" / name, name, {
                    "effect": [fit.params[idx] for fit in fits],
                    "t": [fit.tvalues[idx] for fit in fits],
                    "p": [fit.pvalues[idx] for fit in fits],
                })

    def test_multiple_continuous_predictors(self):
        run_analysis(self.config({"primary_predictors": "age, score"}, branches=("variables",)))
        x = np.column_stack((self.ones, self.data.age, self.data.score))
        fits = [sm.OLS(y, x).fit() for y in (self.variable_y, self.data["ROI_-3"].to_numpy())]
        for i, name in enumerate(("age", "score"), 1):
            table = pd.read_csv(self.root / f"out/variables/{name}/variable_results.csv")
            self.assertEqual(table.outcome_name.tolist(), ["measure.A", "ROI_-3"])
            self.check_coefficients(table, fits, i, "beta")

    def test_mixed_primary_predictors(self):
        run_analysis(self.config({"primary_predictors": "age, group", "covariates": "score"},
                                 {"group": "control"}))
        x = np.column_stack((self.ones, self.group, self.data.age, self.data.score))
        fits = [sm.OLS(y, x).fit() for y in self.roi_y.T]
        directory = self.root / "out/roi"
        self.check_coefficients(pd.read_csv(directory / "age/roi_results.csv"), fits, 4, "beta_age")
        self.check_coefficients(pd.read_csv(directory / "group/a_vs_control.csv"), fits, 1, "beta_group")
        self.assertFalse((directory / "score").exists())

    def test_multiple_categorical_interaction_all_branches_against_statsmodels(self):
        config = self.config(
            {"primary_predictors": "group, exposure, interaction", "covariates": "age"},
            {"group": "control", "exposure": "no", "interaction": "none"},
            branches=("variables", "roi", "voxelwise"),
            extra={
                "coefficient_folders.interaction": {level: f"{level.upper()}_x_Exposure" for level in "abc"},
                "roi_statistics": {"coefficient_header": "beta_Group"},
                "roi_contrast_notes": {"interaction": "Compare exposure differences against control."},
            },
        )
        original_fit = sm.OLS.fit
        with (patch.object(sm.OLS, "fit", autospec=True, side_effect=original_fit) as scalar_fit,
              patch.object(voxelwise_stats, "run_glm", wraps=voxelwise_stats.run_glm) as voxel_fit):
            result = run_analysis(config)
        self.assertEqual(scalar_fit.call_count, 5)  # Three ROIs and two variables, irrespective of the number of tests.
        self.assertEqual(voxel_fit.call_count, 1)
        self.assertEqual(result["design"].index.tolist(), self.data.id.tolist())
        summary = (self.root / "out/analysis_summary.txt").read_text()
        self.assertIn("roi/interaction/C_x_Exposure.csv", summary)
        self.assertIn("Omnibus F-test degrees of freedom: numerator 3, denominator 23", summary)
        self.assertIn("ROI interpretation: Compare exposure differences against control.", summary)

        x = np.column_stack((self.ones, self.group, self.exposure, self.interaction, self.data.age))
        np.testing.assert_allclose(result["design"], x, rtol=1e-13, atol=0)
        voxel_fits = [sm.OLS(y, x).fit() for y in self.y.T]
        roi_fits = [sm.OLS(y, x).fit() for y in self.roi_y.T]
        variable_fits = [sm.OLS(y, x).fit() for y in (self.variable_y, self.data["ROI_-3"].to_numpy())]
        for name, indices in {"group": [1, 2, 3], "exposure": [4], "interaction": [5, 6, 7]}.items():
            roi_folder = self.root / "out/roi" / name
            variables_folder = self.root / "out/variables" / name
            voxel_folder = self.root / "out/voxelwise" / name
            if len(indices) > 1:
                weights = np.eye(x.shape[1])[indices]
                for folder, fits in ((roi_folder, roi_fits), (variables_folder, variable_fits)):
                    table = pd.read_csv(folder / "omnibus_F_results.csv")
                    tests = [fit.f_test(weights) for fit in fits]
                    np.testing.assert_allclose(table["F"], [test.fvalue for test in tests])
                    np.testing.assert_allclose(table["p"], [test.pvalue for test in tests])
                    np.testing.assert_allclose(table["q"], multipletests(table["p"], method="fdr_bh")[1])
                    if folder == roi_folder:
                        self.assertEqual(list(table), ["ROI_ID", "F", "p", "q"])
                        self.assertEqual(table.ROI_ID.tolist(), self.labels)
                    else:
                        np.testing.assert_array_equal(table["df_num"], len(indices))
                        np.testing.assert_array_equal(table["df_resid"], len(x) - x.shape[1])
                tests = [fit.f_test(weights) for fit in voxel_fits]
                self.check_maps(voxel_folder / "omnibus_F", name, {"F": [test.fvalue for test in tests],
                                                                  "p": [test.pvalue for test in tests]})
                index = pd.read_csv(voxel_folder / "coefficient_index.csv")
                self.assertEqual(index.design_column.tolist(), result["design"].columns[indices].tolist())
                names = ([f"{level}_vs_control" for level in "abc"] if name == "group"
                         else [f"{level}_x_Exposure" for level in "ABC"])
                self.assertEqual(index.directory.tolist(), names)
            else:
                names = [None]
            for label, idx in zip(names, indices, strict=True):
                roi = pd.read_csv(roi_folder / (f"{label}.csv" if label else "roi_results.csv"))
                self.assertEqual(list(roi), ["ROI_ID", "beta_Group", "SE", "t", "p", "CI_low", "CI_high",
                                             "direction", "p_survives_p05", "q", "FDR_survives_q05"])
                self.check_coefficients(roi, roi_fits, idx, "beta_Group")
                variables = pd.read_csv(variables_folder / (f"{label}.csv" if label else "variable_results.csv"))
                self.check_coefficients(variables, variable_fits, idx, "beta")
                expected = np.array([[fit.params[idx], fit.bse[idx], fit.tvalues[idx], fit.pvalues[idx],
                                      *fit.conf_int()[idx]] for fit in voxel_fits]).T
                self.check_maps(voxel_folder / label if label else voxel_folder, name,
                                dict(zip(("effect", "se", "t", "p", "ci_low", "ci_high"), expected)))
        self.assertFalse((self.root / "out/voxelwise/age").exists())
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            run_analysis(config)
        self.assertTrue((self.root / "out/voxelwise/interaction/C_x_Exposure/interaction_t.nii.gz").is_file())

    def test_outcome_availability_changes_only_its_own_design_rows(self):
        self.data.loc[[0, 1], "measure.A"] = np.nan
        self.data.loc[:2, "ROI_-3"] = np.nan
        self.data.loc[3, "ROI_-3"] = 0
        self.data["rank_loss"] = self.data["measure.A"].where(self.data.group != "control")
        self.data["constant"] = 0
        self.data["empty"] = ""
        self.data.loc[4, "age"] = np.nan
        config = self.config(
            {"primary_predictors": "group", "covariates": "age", "missing_predictors": "drop"},
            {"group": "control"}, branches=("variables", "roi"),
        )
        config["outcomes"]["variables"] += ["rank_loss", "constant", "empty"]
        # The excluded subject has no image; filtering must precede image resolution.
        (self.root / "images" / f"{self.data.id[4]}.nii.gz").unlink()
        result = run_analysis(config)
        self.assertEqual(len(result["design"]), 31)
        self.assertIn(f"{self.data.id[4]}: missing age", (self.root / "out/cohort_filter.log").read_text())
        base = np.column_stack((self.ones, self.group, self.data.age))
        tests = pd.read_csv(self.root / "out/variables/group/a_vs_control.csv").set_index("outcome_name")
        for name, n in (("measure.A", 29), ("ROI_-3", 28)):
            keep = self.data[name].notna() & self.data.age.notna()
            fit = sm.OLS(self.data.loc[keep, name], base[keep]).fit()
            self.assertEqual(tests.loc[name, "N"], n)
            self.assertEqual(tests.loc[name, "df_resid"], n - base.shape[1])
            self.assertAlmostEqual(tests.loc[name, "p"], fit.pvalues.iloc[1])
        ok = tests["p"].notna()
        np.testing.assert_allclose(tests.loc[ok, "q"], multipletests(tests.loc[ok, "p"], method="fdr_bh")[1])
        self.assertTrue(tests.loc[~ok, ["p", "q", "p_survives_p05"]].isna().all().all())
        summary = (self.root / "out/analysis_summary.txt").read_text()
        self.assertIn("Not tested: rank_loss: rank deficient design", summary)
        self.assertIn("Not tested: constant: constant outcome", summary)
        self.assertIn("Not tested: empty: no available values", summary)
        self.assertEqual(len(pd.read_csv(self.root / "out/roi_features.csv")), 31)

    def test_invalid_design(self):
        for model, refs, problem in (
            ({"primary_predictors": "group, age"}, {"group": "absent"}, "reference.*absent"),
            ({"primary_predictors": "age, nonexistent"}, {}, "missing required.*columns"),
        ):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, problem):
                run_analysis(self.config(model, refs, branches=("variables",)))
        self.data["copy"] = self.data.age
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            run_analysis(self.config({"primary_predictors": "age, copy"}, branches=("variables",)))
        self.data.loc[0, "score"] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing predictor values.*score"):
            run_analysis(self.config({"primary_predictors": "age, score"}, branches=("variables",)))
        self.data = self.data.iloc[:2]
        with self.assertRaisesRegex(ValueError, "no residual degrees of freedom"):
            run_analysis(self.config({"primary_predictors": "age"}, branches=("variables",)))
