"""Complex ACL arithmetic, special values and conjugate Wirtinger adjoints."""

import ctypes

import jittor as jt
import numpy as np
import pytest

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def _acl():
    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1), forbid_backend_fallbacks():
        yield


OPS = ("conj", "abs", "sin", "cos", "exp", "mul", "div")


def _apply(lib, op, x, y=None):
    if op == "mul":
        return x * y
    if op == "div":
        return x / y
    return getattr(lib, op)(x)


def _compare(actual, reference, exact_zeros=False):
    assert str(actual.dtype) == ("complex64" if np.iscomplexobj(reference) else "float32")
    assert tuple(actual.shape) == reference.shape
    actual.sync()
    if reference.size:
        assert actual.location() == "device"
    result = actual.numpy()
    # Inspect lanes independently. A NaN in one lane must not mask the other.
    for component in ([np.real, np.imag] if np.iscomplexobj(reference) else [np.real]):
        got = component(result)
        with np.errstate(over="ignore"):
            want = component(reference).astype(np.float32)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_array_equal(np.isposinf(got), np.isposinf(want))
        np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
        np.testing.assert_allclose(got, want, rtol=8e-6, atol=2e-44 if exact_zeros else 1e-6)
        if exact_zeros:
            zeros = want == 0
            np.testing.assert_array_equal(got[zeros], want[zeros])
            np.testing.assert_array_equal(np.signbit(got[zeros]), np.signbit(want[zeros]))


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("shape", [(), (0, 3), (3, 5), (4099,)])
@pytest.mark.parametrize("lazy", [0, 1])
def test_forward(op, shape, lazy):
    rng = np.random.RandomState(522)
    a, b = [np.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape), np.complex64)
            for _ in range(2)]
    with jt.no_grad(), jt.flag_scope(lazy_execution=lazy):
        x, y = jt.array(a).sync(), jt.array(b).sync()
        _compare(_apply(jt, op, x, y),
                 _apply(np, op, a.astype(np.complex128), b.astype(np.complex128)))


@pytest.mark.parametrize("op", OPS)
def test_special_grid(op):
    values = [0., -0., 1., -1., np.inf, -np.inf, np.nan]
    grid = np.array([complex(a, b) for a in values for b in values], np.complex64)
    if op in ("div", "mul"):
        a, b = np.repeat(grid, len(grid)), np.tile(grid, len(grid))
    else:
        a = b = grid
    with jt.no_grad(), np.errstate(all="ignore"):
        out = _apply(jt, op, jt.array(a), jt.array(b))
        ref = _apply(np, op, a.astype(np.complex128), b.astype(np.complex128))
        _compare(out, ref, exact_zeros=True)


def test_extreme_scales():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    a = np.array([3e38+3e38j, complex(tiny, tiny), 1+2j, 1+0j,
                  complex(3e38, tiny), complex(tiny, 3e38)], np.complex64)
    b = np.array([a[0], a[1], 0, 0, 1, 1j], np.complex64)
    with jt.no_grad(), np.errstate(all="ignore"):
        # A complex64 oracle can overflow on the first quotient. Its exact
        # result is 1+0j, including the positive sign of the imaginary zero.
        _compare(jt.array(a) / jt.array(b), a.astype(np.complex128) / b, True)
        _compare(jt.abs(jt.array(a)), np.abs(a.astype(np.complex128)), True)
        z = np.array([complex(89, np.pi/2), complex(89, tiny),
                      complex(tiny, 90), complex(np.pi/2, -90),
                      complex(3e38, -0.), complex(-0., 3e38)], np.complex64)
        for op in ("exp", "sin", "cos"):
            _compare(_apply(jt, op, jt.array(z)), _apply(np, op, z.astype(np.complex128)), True)


def test_strided_conjugate_payloads():
    bits = np.array([0, 0x80000000, 0x7fc12345, 0xffd43210,
                     0x7f800000, 0xff800000, 1, 0x80000001], np.uint32)
    z = np.tile(bits.view(np.complex64), (7, 1))
    with jt.no_grad():
        x = jt.array(z).transpose(0, 1)[:, 1::2]
        result = x.conj().numpy()
        expected = np.ascontiguousarray(z.T[:, 1::2])
        expected.view(np.uint32)[:, 1::2] ^= np.uint32(0x80000000)
        np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("op", OPS)
def test_retained_gradient_and_hvp(op):
    values = [np.array([0.75+0.5j, -0.5+0.25j], np.complex128)]
    directions = [np.array([-0.25+0.5j, 1-0.5j], np.complex128)]
    if op in ("mul", "div"):
        values.append(np.array([0.5-0.75j, 1+0.5j], np.complex128))
        directions.append(np.array([0.25-0.5j, 0.5+0.25j], np.complex128))

    def objective(args):
        y = _apply(np, op, *args)
        t = y.real + 0.5 * y.imag
        return t * t + t

    def finite_grad(args):
        # Outputs are elementwise, so perturb all entries of one input at once.
        result = []
        for i in range(len(args)):
            def evaluate(offset):
                perturbed = list(args)
                perturbed[i] = args[i] + offset
                return objective(perturbed)

            h = 1e-5
            result.append(((evaluate(h) - evaluate(-h)) +
                           1j * (evaluate(1j*h) - evaluate(-1j*h))) / (2*h))
        return result

    eps = 1e-4
    plus = finite_grad([x + eps*d for x, d in zip(values, directions)])
    minus = finite_grad([x - eps*d for x, d in zip(values, directions)])
    with jt.enable_grad():
        args = [jt.array(x.astype(np.complex64)).start_grad() for x in values]
        y = _apply(jt, op, *args)
        t = y if op == "abs" else y.real + 0.5 * y.imag
        first = jt.grad((t * t + t).sum(), args, retain_graph=True)
        products = [(g * jt.array(d.conj().astype(np.complex64)).stop_grad()).real.sum()
                    for g, d in zip(first, directions)]
        second = jt.grad(sum(products), args)
        for g, ref in zip(first, finite_grad(values)):
            np.testing.assert_allclose(g.numpy(), ref, rtol=2e-5, atol=2e-6)
        for hv, p, m in zip(second, plus, minus):
            np.testing.assert_allclose(hv.numpy(), (p-m)/(2*eps), rtol=4e-5, atol=5e-6)


def test_origin_and_real_cast_adjoints():
    with jt.enable_grad():
        z = jt.array(np.zeros(3, np.complex64)).start_grad()
        np.testing.assert_array_equal(jt.grad(jt.abs(z).sum(), z).numpy(), np.zeros(3))
        r = jt.array(np.array([2., 3.], np.float32)).start_grad()
        c = r.cast("complex64")
        w = jt.array(np.array([1+2j, -2+3j], np.complex64))
        g = jt.grad((c * w).imag.sum(), r)
        assert str(g.dtype) == "float32"
        np.testing.assert_array_equal(g.numpy(), [2., 3.])


@pytest.mark.parametrize("op,code", [
    ("exp", 0), ("abs", 9), ("sin", 11), ("cos", 12), ("mul", 4), ("div", 5),
])
def test_direct_eager(op, code):
    a = np.linspace(-1, 1, 257).astype(np.complex64) + np.complex64(0.25j)
    b = a[::-1].copy()
    with jt.no_grad(), jt.flag_scope(lazy_execution=0):
        x, y = jt.array(a).sync(), jt.array(b).sync()
        if op in ("mul", "div"):
            actual = jt.core._cuda_eager_binary(x, y, code)
        else:
            actual = jt.core._cuda_eager_unary(x, code)
        assert actual is not None
        _compare(actual, _apply(np, op, a.astype(np.complex128), b.astype(np.complex128)))


def test_pair_chain_fusion():
    lib = ctypes.CDLL(jt.core.__file__)
    launches = lib.jt_acl_ascendc_fused_count
    nodes = lib.jt_acl_ascendc_fused_node_count
    launches.restype = nodes.restype = ctypes.c_int64
    previous = lib.jt_acl_ascendc_enabled()
    a = np.linspace(-1, 1, 4099).astype(np.complex64) + np.complex64(0.25j)
    b = a[::-1].copy()
    reference = np.abs(np.sin(a.astype(np.complex128)) * np.exp(b.astype(np.complex128)))
    try:
        with jt.no_grad(), jt.flag_scope(lazy_execution=1, auto_graph_replay=0):
            x, y = jt.array(a).sync(), jt.array(b).sync()
            for enabled in (0, 1):
                lib.jt_acl_ascendc_set_enabled(enabled)
                before = launches(), nodes()
                _compare(jt.abs(jt.sin(x) * jt.exp(y)), reference)
                assert (launches() - before[0], nodes() - before[1]) == (enabled, 4 * enabled)
    finally:
        lib.jt_acl_ascendc_set_enabled(previous)
