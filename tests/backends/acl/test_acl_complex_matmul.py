"""Complex ACL products, including the distinction between transpose and adjoint."""

import jittor as jt
import numpy as np
import pytest

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def _acl():
    require_accelerator("acl")
    from jittor.backends.acl.kernels._soc import supports_fp32_cube

    if not supports_fp32_cube():
        pytest.skip("complex64 matrix products require full FP32 cube arithmetic")
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1), forbid_backend_fallbacks():
        yield


def _sample(rng, shape):
    return (rng.randn(*shape) + 1j * rng.randn(*shape)).astype(np.complex64)


def _op(a, trans):
    return a.swapaxes(-1, -2) if trans else a


def _reduce_to(a, shape):
    while a.ndim > len(shape):
        a = a.sum(axis=0)
    for axis, extent in enumerate(shape):
        if extent == 1:
            a = a.sum(axis=axis, keepdims=True)
    return a


def _check(actual, expected):
    assert str(actual.dtype) == "complex64"
    assert tuple(actual.shape) == expected.shape
    np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("ta,tb", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("ba,bb", [
    ((), ()), ((3,), (3,)), ((3,), ()), ((2, 1), (1, 3)),
    ((2, 1, 1, 1, 1, 1, 1), (1, 1, 1, 1, 1, 1, 2)),
])
def test_product_and_wirtinger_gradients(ta, tb, ba, bb):
    from jittor.backends.acl.kernels.neural import bmm_acl, matmul_acl

    rng = np.random.RandomState(25)
    a = _sample(rng, ba + ((3, 2) if ta else (2, 3)))
    b = _sample(rng, bb + ((4, 3) if tb else (3, 4)))
    left, right = _op(a, ta), _op(b, tb)
    ref = left @ right
    g = _sample(rng, ref.shape)
    with jt.enable_grad():
        x, y = jt.array(a).start_grad(), jt.array(b).start_grad()
        fn = bmm_acl if ba and bb else matmul_acl
        result = fn(x, y, ta, tb)
        dx, dy = jt.grad((result * jt.array(g.conj())).real.sum(), [x, y])
        _check(result, ref)
        _check(dx, _reduce_to(_op(g @ right.conj().swapaxes(-1, -2), ta), a.shape))
        _check(dy, _reduce_to(_op(left.conj().swapaxes(-1, -2) @ g, tb), b.shape))
    with jt.no_grad():
        x, y = jt.array(a).sync(), jt.array(b).sync()
        if ba == bb:
            direct = jt.core._acl_eager_matmul(x, y, ta, tb, False)
            assert direct is not None and direct.is_finished
            _check(direct, ref)
        if not ta and not tb:
            _check(jt.matmul(x, y), ref)
            if len(ba) == len(bb) == 1:
                _check(jt.nn.bmm(x, y), ref)


@pytest.mark.parametrize("shape", [(3,), (2, 3), (3, 2, 3), (2, 1, 2, 3), (2, 3, 0)])
def test_linear_bias_and_gradients(shape):
    rng = np.random.RandomState(37)
    x, w, b = (_sample(rng, s) for s in (shape, (4, shape[-1]), (4,)))
    ref = x @ w.T + b
    g = _sample(rng, ref.shape)
    with jt.enable_grad():
        args = [jt.array(v).start_grad() for v in (x, w, b)]
        value = jt.nn.linear(*args)
        dx, dw, db = jt.grad((value * jt.array(g.conj())).real.sum(), args)
        _check(value, ref)
        _check(dx, g @ w.conj())
        rows = g.size // 4
        _check(dw, g.reshape(rows, 4).T @ x.reshape(rows, shape[-1]).conj())
        _check(db, g.reshape(rows, 4).sum(axis=0))
    with jt.no_grad():
        args = [jt.array(v).sync() for v in (x, w, b)]
        _check(jt.nn.linear(*args), ref)
        if shape[-1]:
            direct = jt.core._acl_fast_linear(*args)
            assert direct is not None and direct.is_finished
            _check(direct, ref)


@pytest.mark.parametrize("a,b", [
    ((0, 2, 3), (1, 3, 4)), ((1, 2, 3), (0, 3, 4)),
    ((2, 0), (0, 4)), ((3, 2, 0), (0, 4)), ((2, 1, 3, 0), (1, 3, 0, 4)),
])
def test_empty_contraction_or_batch(a, b):
    from jittor.backends.acl.kernels.neural import matmul_acl

    x, y = np.zeros(a, np.complex64), np.zeros(b, np.complex64)
    with jt.enable_grad():
        _check(matmul_acl(jt.array(x), jt.array(y)), x @ y)


def test_strided_operands_and_invalid_shapes():
    from jittor.backends.acl.kernels.neural import matmul_acl

    rng = np.random.RandomState(38)
    a = _sample(rng, (2, 4, 6))
    b = _sample(rng, (2, 3, 8))
    x, y = jt.array(a), jt.array(b)
    _check(matmul_acl(x[:, 1::2, ::2], y[:, :, 1::2]), a[:, 1::2, ::2] @ b[:, :, 1::2])
    with pytest.raises(RuntimeError, match="contracted"):
        matmul_acl(x, y)
    with pytest.raises(RuntimeError, match="broadcast"):
        matmul_acl(x, jt.array(_sample(rng, (3, 6, 4))))
