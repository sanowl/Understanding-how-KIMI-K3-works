import pytest
import torch

from k3.attnres import BlockAttnRes


@pytest.mark.parametrize("n_sub,block", [(6, 2), (7, 3), (5, 8)])
def test_two_phase_schedule_matches_naive(n_sub, block):
    """Batched inter-block pass + online-softmax merge (inference) == direct softmax (training)."""
    res = BlockAttnRes(8, n_sub, block).double()
    with torch.no_grad():
        res.queries.normal_()
    emb = torch.randn(2, 5, 8, dtype=torch.float64)
    outs = [torch.randn(2, 5, 8, dtype=torch.float64) * (j + 1) for j in range(n_sub)]
    results = []
    for two_phase in (False, True):
        stream, reads = res.stream(emb, two_phase=two_phase), []
        for j, o in enumerate(outs):
            reads.append(stream.read(j))
            stream.write(j, o)
        final, blocks = stream.finish()
        results.append((torch.stack(reads), final, len(blocks)))
    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1])
    assert results[0][2] == 1 + -(-n_sub // block)   # embedding + ceil(n_sub / block) blocks


def test_zero_init_is_uniform_average():
    res = BlockAttnRes(4, 2, 1)
    emb, o = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
    stream = res.stream(emb)
    stream.read(0)
    stream.write(0, o)
    torch.testing.assert_close(stream.read(1), (emb + o) / 2)
