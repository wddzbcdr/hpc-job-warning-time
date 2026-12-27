import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo"


def run(directory):
    return subprocess.run(
        [sys.executable, "-m", "warningtime", str(directory), "--units", "6", "--interval-s", "3600"],
        cwd=ROOT, capture_output=True, text=True,
    )


class CommandLine(unittest.TestCase):
    def test_demo(self):
        result = run(DEMO)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output, json.loads((DEMO / "expected.json").read_text()))
        self.assertEqual(output["incidents"], {"total": 2, "warned": 1, "expected_uniform": 0.875})
        self.assertEqual(output["checkpoints"]["net_node_seconds"], 4800 - (600 + 780 + 240))

    def test_input_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in DEMO.glob("*.csv"):
                header, *rows = path.read_text().splitlines()
                (Path(tmp) / path.name).write_text("\n".join([header, *reversed(rows)]))
            self.assertEqual(run(tmp).stdout, run(DEMO).stdout)

    def test_malformed_table_never_produces_a_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(DEMO, tmp, dirs_exist_ok=True)
            for data in ["wrong,header\n", "time_s,unit\n42\n", "time_s,unit\n1.2,a\n"]:
                (Path(tmp) / "warnings.csv").write_text(data)
                result = run(tmp)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("warnings.csv", result.stderr)
