import itertools

import torch

from meiteilon.model.mas import generate_path, maximum_path


def brute_force_best(value, n, t):
    best = -1e18
    for cuts in itertools.combinations(range(1, t), n - 1):
        bounds = (0,) + cuts + (t,)
        score = sum(value[i, y].item() for i in range(n) for y in range(bounds[i], bounds[i + 1]))
        best = max(best, score)
    return best


def path_score(path, value):
    return (path * value).sum().item()


def check_valid(path, n, t):
    # every frame exactly one token, every token >= 1 frame, monotonic
    assert torch.all(path[:n, :t].sum(0) == 1)
    assert torch.all(path[:n, :t].sum(1) >= 1)
    idx = path[:n, :t].argmax(0)
    assert torch.all(idx[1:] >= idx[:-1]) and idx[0] == 0 and idx[-1] == n - 1
    assert path[n:].sum() == 0 and path[:, t:].sum() == 0


def test_mas_matches_brute_force_and_backends_agree():
    torch.manual_seed(0)
    B, N, T = 6, 5, 11
    value = torch.randn(B, N, T)
    t_x = torch.tensor([5, 3, 4, 2, 5, 1])
    t_y = torch.tensor([11, 7, 9, 4, 5, 3])
    mask = (torch.arange(N)[None, :, None] < t_x[:, None, None]) & (torch.arange(T)[None, None, :] < t_y[:, None, None])
    mask = mask.float()
    p_numba = maximum_path(value, mask, backend="numba")
    p_torch = maximum_path(value, mask, backend="torch")
    for b in range(B):
        n, t = int(t_x[b]), int(t_y[b])
        check_valid(p_numba[b], n, t)
        check_valid(p_torch[b], n, t)
        best = brute_force_best(value[b], n, t)
        assert abs(path_score(p_numba[b], value[b]) - best) < 1e-4
        assert abs(path_score(p_torch[b], value[b]) - best) < 1e-4


def test_generate_path():
    dur = torch.tensor([[2, 1, 3, 0]])
    mask = torch.ones(1, 4, 6)
    path = generate_path(dur, mask)
    assert path[0].argmax(0).tolist() == [0, 0, 1, 2, 2, 2]
    assert path[0].sum(1).tolist() == [2, 1, 3, 0]
