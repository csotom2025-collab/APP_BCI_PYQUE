import sys
from pathlib import Path

if not __package__:
    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from models.newTraining import data_loader
from models.newTraining.eeg_features import apply_baseline_correction


class _FakeFeatureExtractor:
    def __init__(self, fs):
        self.fs = fs

    def extract_features(self, signals, **kwargs):
        return pd.DataFrame([{"feature": float(signals[0, 0])}])

    def extract_erp_features(self, signals, **kwargs):
        return pd.DataFrame([{"erp": 1.0}])


class DataLoaderBalanceTests(unittest.TestCase):
    def test_baseline_correction_is_independent_for_each_channel_node(self):
        signals = np.array([
            [10.0, 15.0, 17.0, 20.0],
            [100.0, 110.0, 120.0, 130.0],
        ])

        corrected = apply_baseline_correction(
            signals, fs=2, baseline_window_s=(0.0, 0.5)
        )

        np.testing.assert_allclose(corrected[:, 0], [0.0, 0.0])
        np.testing.assert_allclose(corrected[:, 1], [5.0, 10.0])

    def test_baseline_correction_can_share_one_mean_across_channels(self):
        signals = np.array([
            [10.0, 15.0, 17.0, 20.0],
            [100.0, 110.0, 120.0, 130.0],
        ])

        corrected = apply_baseline_correction(
            signals,
            fs=2,
            baseline_window_s=(0.0, 0.5),
            mode="shared_mean",
        )

        np.testing.assert_allclose(corrected[:, 0], [-45.0, 45.0])
        np.testing.assert_allclose(corrected[:, 1], [-40.0, 55.0])

    def _build_captures(self, files, minimum, expected_commands=("A", "C")):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        capture_dir = Path(temp_dir.name) / "User1" / "Letters"
        capture_dir.mkdir(parents=True)
        for filename in files:
            (capture_dir / filename).touch()

        def load_signal(path, channels):
            if Path(path).name == "User1_A_0.csv":
                raise ValueError("grabación inválida")
            return np.array([[1.0, 2.0, 3.0, 4.0]])

        identity = lambda signals, *args, **kwargs: signals
        with (
            patch.object(data_loader, "EEGFeatureExtractor", _FakeFeatureExtractor),
            patch.object(data_loader, "_load_signal_csv", side_effect=load_signal),
            patch.object(data_loader, "apply_notch_filter", side_effect=identity),
            patch.object(data_loader, "apply_bandpass_filter", side_effect=identity),
            patch.object(data_loader, "apply_baseline_correction", side_effect=identity),
            patch.object(data_loader, "apply_zscore_normalization", side_effect=identity),
            patch.object(
                data_loader,
                "COMMANDS_BY_TYPE",
                {"Letters": expected_commands},
            ),
        ):
            return data_loader.build_dataset(
                base_dir=temp_dir.name,
                usuarios=["User1"],
                tp_comandos=["Letters"],
                FS=2,
                channel_names=["N1"],
                apply_baseline=True,
                use_p300_window_only=False,
                use_win_size=False,
                max_recordings_per_class=minimum,
                verbose=False,
            )

    def test_limit_counts_successfully_processed_recordings(self):
        dataset = self._build_captures(
            [
                "User1_A_0.csv",
                "User1_A_1.csv",
                "User1_A_2.csv",
                "User1_C_0.csv",
                "User1_C_1.csv",
                "User1_C_2.csv",
            ],
            minimum=2,
        )

        self.assertEqual(dataset["label"].value_counts().to_dict(), {"A": 2, "C": 2})

    def test_missing_valid_recordings_fail_with_unbalanced_class_details(self):
        with self.assertRaisesRegex(
            ValueError,
            r"(?s)Dataset desbalanceado.*A: faltan 1 \(1/2\)",
        ):
            self._build_captures(
                [
                    "User1_A_0.csv",
                    "User1_A_1.csv",
                    "User1_C_0.csv",
                    "User1_C_1.csv",
                ],
                minimum=2,
            )

    def test_class_without_any_recording_is_reported_as_missing(self):
        with self.assertRaisesRegex(
            ValueError,
            r"B: faltan 2 \(0/2\)",
        ):
            self._build_captures(
                ["User1_A_1.csv", "User1_C_0.csv", "User1_C_1.csv"],
                minimum=2,
                expected_commands=("A", "B", "C"),
            )


if __name__ == "__main__":
    unittest.main()
