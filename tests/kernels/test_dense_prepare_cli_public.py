"""GPU-free checks of the public prepare-dense command line."""

import os
import re
import subprocess
import sys
import unittest


def cli(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "bigrabbit", *arguments],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True, text=True, timeout=30)


def option_names(text):
    return set(re.findall(r"--[a-z][a-z0-9-]*", text))


class DensePrepareCLI(unittest.TestCase):
    def test_help_includes_the_serve_arguments(self):
        serve, prepare = cli("--help"), cli("prepare-dense", "--help")
        self.assertEqual(serve.returncode, 0, serve.stderr)
        self.assertEqual(prepare.returncode, 0, prepare.stderr)
        self.assertLessEqual(option_names(serve.stdout), option_names(prepare.stdout))
        self.assertTrue({"--model", "--gpu", "--dtype", "--tp-size", "--speculative-num-steps",
                         "--max-running-requests", "--runtime-cache-gib", "--dense-quant",
                         "--moe-backend"} <= option_names(prepare.stdout))

    def test_model_is_required(self):
        result = cli("prepare-dense")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--model", result.stderr)

    def test_invalid_argument_values_fail_before_loading(self):
        for flag, value in (("--dtype", "invalid-dtype"),
                            ("--moe-backend", "invalid-backend"),
                            ("--tp-size", "not-an-integer")):
            with self.subTest(flag=flag):
                result = cli("prepare-dense", "--model", "unused-model", flag, value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(flag, result.stderr)
                self.assertIn(value, result.stderr)


if __name__ == "__main__":
    unittest.main()
