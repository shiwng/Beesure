"""Integration: ordinary training loops with the robust ops (mission §1.9)."""
import torch

import robustsoftmax as rs


def test_classification_training_loop():
    torch.manual_seed(0)
    # tiny synthetic problem: 2 Gaussians in 2D -> linear model
    n = 64
    X0 = torch.randn(n // 2, 2) + torch.tensor([2.0, 0.0])
    X1 = torch.randn(n // 2, 2) + torch.tensor([-2.0, 0.0])
    X = torch.cat([X0, X1])
    y = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n // 2, dtype=torch.long)])
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    first = None
    for step in range(100):
        opt.zero_grad()
        loss = rs.cross_entropy(model(X), y, reduction="mean")
        if first is None:
            first = float(loss.detach())
        loss.backward()
        opt.step()
    assert float(loss.detach()) < first * 0.2  # loss decreased substantially
    acc = (model(X).argmax(-1) == y).float().mean()
    assert float(acc) == 1.0


def test_distillation_equal_init_no_drift():
    torch.manual_seed(1)
    teacher = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    student = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    student.load_state_dict(teacher.state_dict())  # exact copy
    X = torch.randn(32, 4)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    with torch.no_grad():
        zT0 = teacher(X)
    # NOTE: the CE-form loss at equality equals the teacher entropy (non-zero);
    # what the paper's §7 property guarantees is the zero STUDENT GRADIENT, so the
    # true distillation objective KL(p_T || q_S) = loss - H(p_T) stays exactly 0.
    grads_before = [p.grad for p in student.parameters() if p.grad is not None]
    for _ in range(50):
        opt.zero_grad()
        with torch.no_grad():
            zT = teacher(X)
        zS = student(X)
        kl = rs.soft_target_cross_entropy(zS, zT, reduction="mean")
        kl.backward()
        for p_ in student.parameters():
            assert p_.grad is not None and float(p_.grad.abs().sum()) == 0.0  # exactly zero grad
        opt.step()
    with torch.no_grad():
        zT = teacher(X)
        zS = student(X)
        kl_true = (torch.softmax(zT, -1) * (torch.log_softmax(zT, -1) - torch.log_softmax(zS, -1))).sum()
    assert float(kl_true) == 0.0  # student did not move at all (KL stays exactly 0)
    # and the student is still bit-identical to the teacher
    for a, b in zip(student.state_dict().values(), teacher.state_dict().values()):
        assert torch.equal(a, b)
    # contrast: the standard formulation's residual gradient drifts the student
    student2 = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    student2.load_state_dict(teacher.state_dict())
    opt2 = torch.optim.Adam(student2.parameters(), lr=1e-3)
    for _ in range(50):
        opt2.zero_grad()
        with torch.no_grad():
            zT = teacher(X)
        zS = student2(X)
        std = -(torch.softmax(zT, -1) * torch.nn.functional.log_softmax(zS, -1)).sum(-1).mean()
        std.backward()
        opt2.step()
    with torch.no_grad():
        kl_true2 = (torch.softmax(teacher(X), -1) * (torch.log_softmax(teacher(X), -1) - torch.log_softmax(student2(X), -1))).sum()
    assert float(kl_true2) > 0  # standard formulation drifts away from the teacher


def test_gradients_flow_through_module_params():
    torch.manual_seed(2)
    model = torch.nn.Linear(3, 4)
    zT = torch.randn(5, 4)
    loss = rs.soft_target_cross_entropy(model(torch.randn(5, 3)), zT, reduction="mean")
    loss.backward()
    assert model.weight.grad is not None and model.weight.grad.abs().sum() > 0


def test_masked_training_rows():
    torch.manual_seed(3)
    model = torch.nn.Linear(2, 3)
    X = torch.randn(8, 2)
    t = torch.randint(0, 3, (8,))
    mask = torch.tensor([True] * 6 + [False, False])  # last two rows are padding
    loss = rs.cross_entropy(model(X), t, reduction="mean", mask=mask)
    loss.backward()
    assert float(loss.detach()) > 0
