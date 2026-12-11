import unittest
from unittest.mock import patch

import torch

from train import MODEL_CONFIG
from ultralytics import YOLO
from ultralytics.cfg import get_cfg


class JointTrainingTests(unittest.TestCase):
    def test_complete_schedule_through_detector(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        detector = YOLO(str(MODEL_CONFIG), task="detect").model.train()
        detector.args = get_cfg()
        enhancer = detector.model[0]
        batch = {
            "img": torch.rand(2, 3, 64, 64),
            "cls": torch.zeros(2, 1),
            "batch_idx": torch.tensor([0, 1]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.4, 0.4, 0.3, 0.3]]),
        }
        scheduled = {}
        forward_with_losses = enhancer.forward_with_losses

        def record(images, step):
            enhanced, losses = forward_with_losses(images, step)
            for value in losses.values():
                self.assertTrue(value.requires_grad)
            scheduled[step] = {name: value.detach() for name, value in losses.items()}
            return enhanced, losses

        with patch.object(enhancer, "forward_with_losses", record):
            for step in range(1, 9):
                total, detection_items = detector(batch)
                self.assertEqual(total.ndim, 0)
                self.assertEqual(detection_items.numel(), 3)
                expected = detection_items.sum() * batch["img"].shape[0] + sum(scheduled[step].values())
                torch.testing.assert_close(total.detach(), expected)
        self.assertEqual([step for step, terms in scheduled.items() if "loss_t" in terms], [4, 8])
        self.assertEqual([step for step, terms in scheduled.items() if "loss_fa" in terms], [8])
        total.backward()
        gradient = enhancer.t_head.out_conv.weight.grad
        self.assertTrue(torch.isfinite(gradient).all() and gradient.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
