import unittest
from pathlib import Path

import torch
import yaml
from PIL import Image

from cmc.config import load_config, validate_config
from cmc.motion import flow, motion_cost
from cmc.training import cost_multiplier


class PipelineTests(unittest.TestCase):
    def test_motion_settings(self):
        config = load_config()
        validate_config(dict(config, guidance_scale=4.5, block_index=0, timestep_weighting=[1] * 10))
        for key, value in [("block_index", 30), ("guidance_scale", -1), ("timestep_weighting", [1] * 9)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_config({**config, key: value})

    def test_examples(self):
        root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load((root / "config.yaml").read_text())
        for example in config["examples"].values():
            self.assertTrue(example["reference"] and example["prompt"])
            with Image.open(root / example["video"]) as gif:
                self.assertGreaterEqual(gif.n_frames, 16)

    def test_translation_and_gradient(self):
        frame = torch.eye(9).reshape(3, 3, 9)
        tokens = torch.cat([frame, frame.roll(1, dims=1)]).reshape(18, 9)
        reference = flow(tokens, 3, 3, hard=True)
        self.assertEqual(reference[1, 4].tolist(), [1, 0])
        current = flow(tokens.requires_grad_(), 3, 3, hard=False)
        motion_cost(current, reference).backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertGreater(tokens.grad.norm().item(), 0)

    def test_static_reference(self):
        target = torch.zeros(4, 9, 2)
        self.assertEqual(motion_cost(target + 1, target).item(), 1)

    def test_cost_schedule(self):
        self.assertEqual([cost_multiplier(i) for i in (0, 29, 30, 50, 100, 200)],
                         [50, 50, 30, 10, 5, 1])


if __name__ == "__main__":
    unittest.main()
