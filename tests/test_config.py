from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ownvoice.config import AppConfig, config_to_dict, load_config, validate_config


class ConfigTests(unittest.TestCase):
    def test_defaults_validate(self) -> None:
        config = AppConfig()
        validate_config(config)
        self.assertEqual(config.audio.capture_rate, 48000)
        self.assertEqual(config.model.threads, 3)
        self.assertTrue(config.policy.fail_closed)
        self.assertTrue(config.drift.enabled)

    def test_load_default_toml(self) -> None:
        path = Path(__file__).resolve().parent.parent / "configs" / "default.toml"
        config = load_config(path)
        self.assertEqual(config.audio.output_device, "CABLE Input")
        self.assertEqual(config.audio.block_ms, 40.0)
        self.assertEqual(config.model.precision, "int8")
        self.assertEqual(config.drift.max_correction_ppm, 2000.0)
        self.assertFalse(config.dsp.enabled)
        self.assertEqual(config.dsp.stages, [])

    def test_unknown_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.toml"
            path.write_text("[audio]\nnot_a_key = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_invalid_rate_rejected(self) -> None:
        config = AppConfig()
        config.audio.capture_rate = 44100
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_fail_open_requires_explicit_flag(self) -> None:
        config = AppConfig()
        config.policy.fail_closed = False
        with self.assertRaises(ValueError):
            validate_config(config)
        config.policy.allow_fail_open = True
        validate_config(config)

    def test_config_to_dict(self) -> None:
        data = config_to_dict(AppConfig())
        self.assertIn("audio", data)
        self.assertIn("drift", data)
        self.assertEqual(data["model"]["name"], "voxlock")


if __name__ == "__main__":
    unittest.main()
