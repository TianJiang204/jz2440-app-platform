import copy
import unittest
from pathlib import Path

from apps.runboard.collector.experiment_detector import ExperimentDetector
from apps.runboard.collector.parsers import GPUProcess, ProcessInfo, parse_nvidia_compute, parse_nvidia_gpus
from apps.runboard.shared.board_protocol import ProtocolError, decode_frame, encode_state
from apps.runboard.shared.state_model import load_snapshot, validate_snapshot
from apps.runboard.preview.test_preview_render import render, render_canvas
from apps.runboard.preview.runboard_preview import COLORS


MOCK = Path(__file__).parent / "shared" / "mocks" / "dual_gpu.json"


class DualGpuTests(unittest.TestCase):
    def setUp(self):
        self.data = copy.deepcopy(load_snapshot(MOCK).data)

    def test_nvidia_uuid_rows_and_cross_card_child_grouping(self):
        devices = parse_nvidia_gpus("0, GPU-A, GPU, 80, 4096, 16384, 45\n1, GPU-B, GPU, 10, 1024, 16384, 40")
        self.assertEqual([d.uuid for d in devices], ["GPU-A", "GPU-B"])
        rows = parse_nvidia_compute("101, GPU-A, python, 1000\n101, GPU-B, python, 400\n102, GPU-A, python, 300")
        processes = {100: ProcessInfo(100, 1, "USER-A", 100, "S", "bash launch"),
                     101: ProcessInfo(101, 100, "USER-A", 90, "R", "python train.py"),
                     102: ProcessInfo(102, 101, "USER-A", 80, "S", "python worker")}
        jobs = ExperimentDetector().detect(processes, rows)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["_gpuMemoryByUUID"], {"GPU-A": 1300, "GPU-B": 400})

    def test_rb1_keeps_highest_two_and_reports_extra(self):
        frame = encode_state(self.data)
        self.assertLessEqual(len(frame), 767)
        devices = decode_frame(frame)["server"]["gpu"]["devices"]
        self.assertEqual([x["user"] for x in devices[0]["experiments"]], ["USER-A", "USER-B"])
        self.assertEqual(devices[0]["additionalExperiments"], 1)
        self.assertEqual(devices[1]["experiments"][0]["name"], devices[0]["experiments"][0]["name"])

    def test_preview_uses_cpu_ram_header_and_blue_vram_bars(self):
        canvas = render_canvas(validate_snapshot(self.data))
        self.assertIn("CPU 18% RAM 19%", canvas.texts)
        self.assertFalse(any(str(t).startswith("CPU ") and "GPU" in str(t) for t in canvas.texts))
        blue_fills = [kwargs for _, kwargs in canvas.rectangle_calls if kwargs.get("fill") == COLORS["blue"]]
        self.assertGreaterEqual(len(blue_fills), 2)

    def test_single_idle_and_offline_preview(self):
        devices = self.data["server"]["gpu"]["devices"]
        devices.pop()
        devices[0]["experiments"] = []
        self.assertIn("IDLE", render(validate_snapshot(self.data)))
        self.data["server"]["status"] = "offline"
        displayed = render(validate_snapshot(self.data))
        self.assertIn("SERVER OFFLINE", displayed)
        self.assertNotIn("GPU 0", displayed)

    def test_long_names_are_bounded_without_losing_counts(self):
        for device in self.data["server"]["gpu"]["devices"]:
            for item in device["experiments"]:
                item["name"] = "X" * 700
        frame = encode_state(self.data)
        self.assertLessEqual(len(frame), 767)
        devices = decode_frame(frame)["server"]["gpu"]["devices"]
        self.assertTrue(devices[0]["experiments"][0]["name"].startswith("XXXXX"))
        self.assertEqual(devices[0]["additionalExperiments"], 1)

    def test_unidentified_process_does_not_get_a_fabricated_name(self):
        processes = {100: ProcessInfo(100, 1, "USER-A", 100, "S", "tmux"),
                     101: ProcessInfo(101, 100, "USER-A", 90, "R", "python -c something")}
        jobs = ExperimentDetector().detect(processes, [GPUProcess(101, "python", 1000, "GPU-A")])
        self.assertEqual(jobs[0]["name"], "UNKNOWN")

    def test_explicit_module_provides_identity(self):
        processes = {100: ProcessInfo(100, 1, "USER-A", 100, "S", "tmux"),
                     101: ProcessInfo(101, 100, "USER-A", 90, "R", "python -m research.experiment_alpha")}
        jobs = ExperimentDetector().detect(processes, [GPUProcess(101, "python", 1000, "GPU-A")])
        self.assertEqual(jobs[0]["name"], "experiment_alpha")

    def test_worker_module_uses_explicit_parent_package(self):
        processes = {100: ProcessInfo(100, 1, "USER-A", 100, "S", "tmux"),
                     101: ProcessInfo(101, 100, "USER-A", 90, "R", "python -m research_stage.worker")}
        jobs = ExperimentDetector().detect(processes, [GPUProcess(101, "python", 1000, "GPU-A")])
        self.assertEqual(jobs[0]["name"], "research_stage")

    def test_unicode_extreme_names_fit_and_decode_cleanly(self):
        for device in self.data["server"]["gpu"]["devices"]:
            for item in device["experiments"]:
                item["name"] = "实验" * 100
                item["user"] = "用户" * 100
        frame = encode_state(self.data)
        self.assertLessEqual(len(frame), 767)
        decoded = decode_frame(frame)
        self.assertTrue(decoded["server"]["gpu"]["devices"][0]["experiments"][0]["name"].startswith("实验"))


if __name__ == "__main__":
    unittest.main()
