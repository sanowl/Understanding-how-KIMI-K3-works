import argparse

import torch

from bench.tasks import IGNORE, MQARTask, ParityTask, accuracy, mqar_batch, parity_batch


def test_mqar_targets_are_the_values_of_the_queried_keys():
    gen = torch.Generator().manual_seed(0)
    x, y = mqar_batch(4, n_pairs=10, n_queries=6, gen=gen)
    assert x.shape == y.shape == (4, 2 * 10 + 2 * 6 - 1)
    for b in range(4):
        pairs = {int(x[b, 2 * i]): int(x[b, 2 * i + 1]) for i in range(10)}
        assert len(pairs) == 10                        # keys are distinct
        scored = (y[b] != IGNORE).nonzero().flatten()
        assert len(scored) == 6
        for pos in scored:
            assert int(y[b, pos]) == pairs[int(x[b, pos])]   # answer = value stored with that key


def test_parity_targets_and_eval_suite_are_fixed():
    x, y = parity_batch(3, 20, torch.Generator().manual_seed(0))
    assert torch.equal(y, x.cumsum(1) % 2)
    a, b = ParityTask().eval_suite(8), ParityTask().eval_suite(8)
    assert all(torch.equal(a[k][0], b[k][0]) for k in a)            # identical every time
    assert (a["len=128:last"][1] != IGNORE).sum() == 8              # only the last position scored


def test_accuracy_ignores_unscored_positions():
    logits = torch.zeros(1, 3, 5)
    logits[0, 0, 2] = logits[0, 2, 4] = 1
    assert accuracy(logits, torch.tensor([[2, IGNORE, 1]])) == (1, 2)


def test_one_tiny_run_end_to_end(tmp_path, monkeypatch):
    import bench.run as run
    monkeypatch.setattr(run, "OUT", tmp_path)
    args = argparse.Namespace(steps=2, batch=4, eval_size=4, optim="muon_perhead", lr_muon=0.02,
                              lr_adam=3e-3, device="cpu")
    res = run.run_one("parity", "k3_beta2", 0, args)
    assert res["config"]["kda_beta_max"] == 2.0 and res["steps"] == 2
    assert all(0.0 <= a <= 1.0 for a in res["eval"].values())
    assert set(res["eval"]) == set(ParityTask().eval_suite(1))
    assert MQARTask().eval_suite(2)["pairs=96"][0].shape[1] == 2 * 96 + 2 * 16 - 1
