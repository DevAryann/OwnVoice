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
        self.assertTrue(config.dsp.enabled)
        self.assertEqual(
            config.dsp.stages,
            ["hpf", "eq", "makeup", "agc", "expander", "limiter"],
        )
        self.assertTrue(config.dsp.limiter.enabled)
        self.assertEqual(config.dsp.limiter.ceiling_dbtp, -1.5)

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
        self.assertIn("limiter", data["dsp"])

    def test_unknown_dsp_stage_rejected(self) -> None:
        config = AppConfig()
        config.dsp.stages = ["hpf", "not_a_stage"]
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_invalid_limiter_ceiling_rejected(self) -> None:
        config = AppConfig()
        config.dsp.limiter.ceiling_dbtp = 0.0
        with self.assertRaises(ValueError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
