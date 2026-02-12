#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Integration tests for end-to-end results CSV flow.

Scope:
- Simulate the experiment flow from Subject ID entry to saved CSV row.
- Verify data is written to data/results.csv with SubjectID as first column.
- Verify subsequent runs append rows.
"""

import os
import types
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import experiment


def _build_sample_records():
    """
    Build synthetic samples with 3 drawing strokes and 2 pen lifts:
    hovering -> drawing -> hovering -> drawing -> hovering -> drawing.
    """
    times = [round(i * 0.1, 4) for i in range(10)]
    points = [
        (0.00, 0.00, 0.00, "hovering"),
        (0.01, 0.01, 0.45, "drawing"),
        (0.02, 0.02, 0.50, "drawing"),
        (0.02, 0.02, 0.00, "hovering"),
        (0.03, 0.03, 0.47, "drawing"),
        (0.04, 0.04, 0.52, "drawing"),
        (0.04, 0.04, 0.00, "hovering"),
        (0.05, 0.05, 0.00, "hovering"),
        (0.06, 0.06, 0.60, "drawing"),
        (0.07, 0.07, 0.62, "drawing"),
    ]

    records = []
    for t, (x, y, pressure, status) in zip(times, points):
        records.append(
            {
                "time": t,
                "x": x,
                "y": y,
                "x_screen": 0,
                "y_screen": 0,
                "pressure": pressure,
                "rotation": 0,
                "z": 0,
                "tangential_pressure": 0,
                "button_state": 1 if pressure > 0 else 0,
                "status": status,
            }
        )
    return records


class _FakeSpiralStimulus:
    """Minimal stimulus API needed by _save_trial_data()."""

    def __init__(self):
        self.vertices = np.array(
            [
                [0.00, 0.00],
                [0.02, 0.02],
                [0.04, 0.04],
                [0.06, 0.06],
                [0.08, 0.08],
            ]
        )

    def get_safe_zone_threshold(self, _win_height_px):
        return 0.03


class _Closable:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class TestExperimentFlowResultsCSV(unittest.TestCase):
    def _build_testable_app(self, subject_id):
        """
        Create ExperimentFlow instance without launching PsychoPy window.
        The run() method is used unchanged, while screen methods are mocked.
        """
        app = experiment.ExperimentFlow.__new__(experiment.ExperimentFlow)
        app.subject_id = ""
        app.trial_count = 0
        app.actual_size = (1200, 800)
        app.stimulus = _FakeSpiralStimulus()
        app.tablet_input = _Closable()
        app.win = _Closable()

        def fake_run_login(self):
            self.subject_id = subject_id

        def fake_run_instructions(self):
            return None

        def fake_run_task(self):
            self.trial_count += 1
            self.stimulus = _FakeSpiralStimulus()
            self._save_trial_data(_build_sample_records())

        app.run_login = types.MethodType(fake_run_login, app)
        app.run_instructions = types.MethodType(fake_run_instructions, app)
        app.run_task = types.MethodType(fake_run_task, app)
        return app

    def test_end_to_end_from_subject_id_to_results_csv_row(self):
        with tempfile.TemporaryDirectory() as temp_data_dir:
            with mock.patch.object(experiment, "DATA_DIR", temp_data_dir), mock.patch.object(
                experiment, "SAVE_RAW_DATA", False
            ):
                app = self._build_testable_app("TEST_SUBJECT_001")
                app.run()

                results_path = os.path.join(temp_data_dir, experiment.RESULTS_FILENAME)
                self.assertTrue(os.path.exists(results_path), "results.csv should be created")

                df = pd.read_csv(results_path)
                self.assertEqual(df.columns[0], "SubjectID", "SubjectID must be first column")
                self.assertEqual(len(df), 1, "One finished run should write one row")
                self.assertEqual(df.loc[0, "SubjectID"], "TEST_SUBJECT_001")
                self.assertEqual(int(df.loc[0, "Trial"]), 1)

                # Key metrics expected in output table
                self.assertIn("BoundaryCrossings", df.columns)
                self.assertIn("StrokeCount", df.columns)
                self.assertIn("PenLiftCount", df.columns)
                self.assertNotIn("MeanTiltMagnitude", df.columns)
                self.assertNotIn("TiltVariability", df.columns)
                self.assertNotIn("HasTiltData", df.columns)

                # Synthetic trajectory produces 3 strokes and 2 lifts
                self.assertEqual(int(df.loc[0, "StrokeCount"]), 3)
                self.assertEqual(int(df.loc[0, "PenLiftCount"]), 2)

                # results_only mode: no raw export by default
                raw_files = [f for f in os.listdir(temp_data_dir) if f.endswith("_raw.csv")]
                self.assertEqual(raw_files, [])

                self.assertTrue(app.tablet_input.closed)
                self.assertTrue(app.win.closed)

    def test_second_run_appends_another_row(self):
        with tempfile.TemporaryDirectory() as temp_data_dir:
            with mock.patch.object(experiment, "DATA_DIR", temp_data_dir), mock.patch.object(
                experiment, "SAVE_RAW_DATA", False
            ):
                app_1 = self._build_testable_app("TEST_SUBJECT_A")
                app_1.run()
                app_2 = self._build_testable_app("TEST_SUBJECT_B")
                app_2.run()

                results_path = os.path.join(temp_data_dir, experiment.RESULTS_FILENAME)
                df = pd.read_csv(results_path)

                self.assertEqual(len(df), 2, "Two runs should append two rows")
                self.assertEqual(df.loc[0, "SubjectID"], "TEST_SUBJECT_A")
                self.assertEqual(df.loc[1, "SubjectID"], "TEST_SUBJECT_B")

    def test_raw_export_schema_excludes_tilt_columns(self):
        with tempfile.TemporaryDirectory() as temp_data_dir:
            with mock.patch.object(experiment, "DATA_DIR", temp_data_dir), mock.patch.object(
                experiment, "SAVE_RAW_DATA", True
            ):
                app = self._build_testable_app("TEST_SUBJECT_RAW")
                app.run()

                raw_files = [f for f in os.listdir(temp_data_dir) if f.endswith("_raw.csv")]
                self.assertEqual(len(raw_files), 1, "Exactly one raw file should be exported")

                raw_df = pd.read_csv(os.path.join(temp_data_dir, raw_files[0]))
                self.assertNotIn("tilt_x", raw_df.columns)
                self.assertNotIn("tilt_y", raw_df.columns)


if __name__ == "__main__":
    unittest.main()
