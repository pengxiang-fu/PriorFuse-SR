from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.train import make_scheduler


class TrainingTests(unittest.TestCase):
    def test_warmup_and_decay_update_numbers(self):
        opt = torch.optim.Adam(torch.nn.Linear(1, 1).parameters(), lr=2e-4)
        scheduler = make_scheduler(opt, {'milestones': [3, 5], 'warmup': 2})
        rates = []
        for _ in range(6):
            rates.append(opt.param_groups[0]['lr'])
            opt.step()
            scheduler.step()
        np.testing.assert_allclose(rates, [1e-4, 2e-4, 2e-4, 1e-4, 1e-4, 5e-5])

    def test_warmup_resume_exact_rates(self):
        config = {'milestones': [7], 'warmup': 5}
        opt = torch.optim.Adam(torch.nn.Linear(1, 1).parameters(), lr=2e-4)
        scheduler = make_scheduler(opt, config)
        for _ in range(3):
            opt.step(); scheduler.step()
        opt2 = torch.optim.Adam(torch.nn.Linear(1, 1).parameters(), lr=2e-4)
        sched2 = make_scheduler(opt2, config)
        opt2.load_state_dict(opt.state_dict()); sched2.load_state_dict(scheduler.state_dict())
        for _ in range(8):
            self.assertEqual(opt.param_groups[0]['lr'], opt2.param_groups[0]['lr'])
            opt.step(); scheduler.step(); opt2.step(); sched2.step()
