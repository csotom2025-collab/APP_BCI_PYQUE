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
        return pd.DataFrame([
            {"feature": float(signals[0, index])}
            for index in range(signals.shape[1])
        ])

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
            patch.object(data_loader.config, "MAX_RECORDINGS_PER_CLASS", None),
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

        self.assertEqual(dataset["label"].value_counts().to_dict(), {"A": 8, "C": 8})
        self.assertEqual(
            dataset.groupby("label")["trial"].nunique().to_dict(),
            {"A": 8, "C": 8},
        )

    def test_requested_limits_30_40_and_50_balance_every_command(self):
        files = [
            f"User1_{command}_{trial}.csv"
            for command in ("A", "C")
            for trial in range(55)
        ]

        for requested_count in (30, 40, 50):
            with self.subTest(requested_count=requested_count):
                dataset = self._build_captures(
                    files,
                    minimum=requested_count,
                )

                self.assertEqual(
                    dataset["label"].value_counts().to_dict(),
                    {
                        "A": requested_count * 4,
                        "C": requested_count * 4,
                    },
                )

    def test_balances_extracted_windows_when_recordings_emit_different_counts(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        capture_dir = Path(temp_dir.name) / "User1" / "Letters"
        capture_dir.mkdir(parents=True)
        for command in ("A", "C"):
            for trial in range(2):
                (capture_dir / f"User1_{command}_{trial}.csv").touch()

        def load_signal(path, channels):
            sample_count = 4 if "_A_" in Path(path).name else 2
            return np.arange(sample_count, dtype=float).reshape(1, -1)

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
                {"Letters": ("A", "C")},
            ),
        ):
            dataset = data_loader.build_dataset(
                base_dir=temp_dir.name,
                usuarios=["User1"],
                tp_comandos=["Letters"],
                FS=2,
                channel_names=["N1"],
                apply_baseline=True,
                use_p300_window_only=False,
                use_win_size=False,
                max_recordings_per_class=2,
                verbose=False,
            )

        self.assertEqual(dataset.groupby("label").size().to_dict(), {"A": 4, "C": 4})

    def test_automatic_balance_uses_maximum_common_valid_recordings(self):
        dataset = self._build_captures(
            [
                "User1_A_0.csv",
                "User1_A_1.csv",
                "User1_A_2.csv",
                "User1_A_3.csv",
                "User1_C_0.csv",
                "User1_C_1.csv",
                "User1_C_2.csv",
                "User1_C_3.csv",
            ],
            minimum=None,
        )

        self.assertEqual(dataset["label"].value_counts().to_dict(), {"A": 12, "C": 12})
        self.assertEqual(
            dataset.groupby("label")["trial"].apply(set).to_dict(),
            {
                "A": set(range(12)),
                "C": set(range(12)),
            },
        )
        self.assertEqual(
            dataset["feature"].tolist(),
            [1.0, 2.0, 3.0, 4.0] * 6,
        )

    def test_automatic_balance_matches_counts_across_command_types(self):
        files_by_type = {
            "Letters": [
                "User1_A_0.csv",
                "User1_A_1.csv",
                "User1_A_2.csv",
                "User1_C_0.csv",
                "User1_C_1.csv",
                "User1_C_2.csv",
            ],
            "Numbers": [
                "User1_1_0.csv",
                "User1_1_1.csv",
                "User1_2_0.csv",
                "User1_2_1.csv",
                "User1_2_2.csv",
                "User1_2_3.csv",
            ],
        }
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        for tp, files in files_by_type.items():
            capture_dir = Path(temp_dir.name) / "User1" / tp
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
            patch.object(data_loader.config, "MAX_RECORDINGS_PER_CLASS", None),
            patch.object(
                data_loader,
                "COMMANDS_BY_TYPE",
                {"Letters": ("A", "C"), "Numbers": ("1", "2")},
            ),
        ):
            dataset = data_loader.build_dataset(
                base_dir=temp_dir.name,
                usuarios=["User1"],
                tp_comandos=list(files_by_type),
                FS=2,
                channel_names=["N1"],
                apply_baseline=True,
                use_p300_window_only=False,
                use_win_size=False,
                verbose=False,
            )

        self.assertEqual(
            dataset.groupby("label").size().to_dict(),
            {"1": 8, "2": 8, "A": 8, "C": 8},
        )

    def test_requested_limit_above_available_uses_maximum_common_count(self):
        dataset = self._build_captures(
            [
                "User1_A_0.csv",
                "User1_A_1.csv",
                "User1_A_2.csv",
                "User1_C_0.csv",
                "User1_C_1.csv",
                "User1_C_2.csv",
                "User1_C_3.csv",
            ],
            minimum=50,
        )

        self.assertEqual(dataset["label"].value_counts().to_dict(), {"A": 8, "C": 8})

    def test_requested_limit_balances_down_when_class_has_fewer_valid_recordings(self):
        dataset = self._build_captures(
            [
                "User1_A_0.csv",
                "User1_A_1.csv",
                "User1_C_0.csv",
                "User1_C_1.csv",
            ],
            minimum=2,
        )

        self.assertEqual(dataset["label"].value_counts().to_dict(), {"A": 4, "C": 4})

    def test_class_without_any_recording_is_reported_as_missing(self):
        with self.assertRaisesRegex(
            ValueError,
            r"Letters / B: 0 muestras válidas",
        ):
            self._build_captures(
                ["User1_A_1.csv", "User1_C_0.csv", "User1_C_1.csv"],
                minimum=2,
                expected_commands=("A", "B", "C"),
            )


if __name__ == "__main__":
    unittest.main()
