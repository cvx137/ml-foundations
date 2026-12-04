import math

import torch

from micrograd.engine import Value


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def test_1_add_backward():
    a, b = Value(2.0), Value(-3.0)
    c = a + b
    c.backward()
    assert a.grad == 1.0 and b.grad == 1.0


def test_1_gradient_accumulation():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert a.grad == 2.0


def test_2_mul():
    a, b = Value(2.0), Value(-3.0)
    c = a * b
    c.backward()
    assert a.grad == -3.0 and b.grad == 2.0


def test_3_pow_and_div():
    a, b = Value(3.0), Value(2.0)
    c = a**2 / b
    c.backward()
    assert close(a.grad, 3.0) and close(b.grad, -2.25)


def test_4_tanh():
    a = Value(0.5)
    b = a.tanh()
    b.backward()
    assert close(a.grad, 1 - math.tanh(0.5) ** 2)


def test_5_vs_pytorch():
    x = Value(-4.0)
    z = 2 * x + 2 + x
    q = z.tanh() + z * x
    h = (z * z).tanh()
    y = h + q + q * x / 3 - z**2
    y.backward()

    xt = torch.tensor(-4.0, dtype=torch.double, requires_grad=True)
    zt = 2 * xt + 2 + xt
    qt = zt.tanh() + zt * xt
    ht = (zt * zt).tanh()
    yt = ht + qt + qt * xt / 3 - zt**2
    yt.backward()

    assert close(y.data, yt.item())
    assert close(x.grad, xt.grad.item())
