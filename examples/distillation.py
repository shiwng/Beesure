"""Example B — Distillation: identical teacher/student init, fixed vs standard soft-target CE.

The paper's Sec. 7 scenario: a student initialized exactly with the teacher's
weights should not move. The standard formulation's residual gradient drifts
the student away; RobustSoftmax's Eq 9 gradient is exactly zero at equality.

Run: python examples/distillation.py
"""
import torch

import robustsoftmax as rs


def distill(student, teacher, X, steps, use_rs):
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        with torch.no_grad():
            zT = teacher(X)
        zS = student(X)
        if use_rs:
            loss = rs.soft_target_cross_entropy(zS, zT, reduction="mean")
        else:
            loss = -(torch.softmax(zT, -1) * torch.nn.functional.log_softmax(zS, -1)).sum(-1).mean()
        loss.backward()
        opt.step()


def drift(teacher, student, X):
    """Max |z_S - z_T| over the dataset: exactly 0 iff the student never moved."""
    with torch.no_grad():
        return float((student(X) - teacher(X)).abs().max())


def main():
    torch.manual_seed(0)
    teacher = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    X = torch.randn(32, 4)

    student_rs = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    student_rs.load_state_dict(teacher.state_dict())
    student_std = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    student_std.load_state_dict(teacher.state_dict())

    print(f"initial max logit drift: {drift(teacher, student_rs, X):.3e} (both students)")
    distill(student_rs, teacher, X, steps=50, use_rs=True)
    distill(student_std, teacher, X, steps=50, use_rs=False)
    print(f"after 50 Adam steps (lr=1e-3):")
    print(f"  RobustSoftmax student max logit drift: {drift(teacher, student_rs, X):.3e}  (stays at the teacher)")
    print(f"  standard formulation  max logit drift: {drift(teacher, student_std, X):.3e}  (drifts away)")
    print("\nThe fixed gradient is exactly zero at identical logits; the standard one is not.")


if __name__ == "__main__":
    main()
