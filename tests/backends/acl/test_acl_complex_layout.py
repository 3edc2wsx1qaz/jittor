"""Complex ACL layout paths must preserve every bit and logical axis."""

import jittor as jt
import numpy as np
import pytest

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def _acl():
    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        yield


def _order(rank, pattern):
    axes = list(range(rank))
    if pattern == "reverse":
        return axes[::-1]
    if pattern == "rotate":
        return axes[3:] + axes[:3]
    if pattern == "swaps":
        axes[0], axes[2] = axes[2], axes[0]
        axes[-1], axes[-3] = axes[-3], axes[-1]
        return axes
    return axes[::2] + axes[1::2]


def _bits(x, expected):
    assert str(x.dtype) == "complex64"
    assert tuple(x.shape) == expected.shape
    np.testing.assert_array_equal(x.numpy().view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("rank", [8, 9, 12, 16])
@pytest.mark.parametrize("pattern", ["reverse", "rotate", "swaps", "interleaved"])
@pytest.mark.parametrize("views", [0, 1])
def test_permute_roundtrip(rank, pattern, views):
    axes = _order(rank, pattern)
    inverse = np.argsort(axes).tolist()
    # Include signed zeros, subnormals and NaNs with distinct payloads.
    words = np.arange(2 ** (rank + 1), dtype=np.uint32)
    words[:4] = [0, 0x80000000, 0x7fc00001, 0xffc00002]
    a = words.view(np.complex64).reshape((2,) * rank)
    with jt.no_grad(), jt.flag_scope(transpose_storage_view=views):
        x = jt.array(a).sync()
        y = x.permute([i - rank for i in axes]).contiguous().sync()
        _bits(y, a.transpose(axes))
        _bits(y.permute(inverse).contiguous(), a)


@pytest.mark.parametrize("rank", [9, 12, 16])
def test_offset_strides_and_singletons(rank):
    shape = tuple(1 if i % 3 == 1 else 2 for i in range(rank - 1)) + (5,)
    a = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    a = (a + 1j * (a + 1)).astype(np.complex64)
    axes = _order(rank, "reverse")
    with jt.no_grad(), jt.flag_scope(transpose_storage_view=1):
        x = jt.array(a).sync()
        view = jt.core.ops.getitem(x, (slice(None),) * (rank - 1) + (slice(1, None, 2),))
        _bits(view.permute(axes).contiguous(), a[..., 1::2].transpose(axes))


@pytest.mark.parametrize("rank", [8, 9, 12, 16])
@pytest.mark.parametrize("views", [0, 1])
def test_inverse_gradient(rank, views):
    axes = _order(rank, "interleaved")
    shape = (2,) * rank
    weights = np.arange(2 ** (rank + 1), dtype=np.float32).reshape(-1, 2)
    with jt.enable_grad(), jt.flag_scope(transpose_storage_view=views):
        x = jt.array(np.ones(shape, np.complex64)).start_grad()
        y = x.permute(axes).contiguous().reshape([-1])
        pairs = jt.reinterpret_view(y, list(weights.shape), "float32")
        dx = jt.grad((pairs * jt.array(weights)).sum(), x)
        expected = weights.view(np.complex64).reshape(shape).transpose(np.argsort(axes))
        _bits(dx.contiguous(), expected)


@pytest.mark.parametrize("rank", [9, 12, 16])
def test_alternating_expand_sum_scan(rank):
    shape = (2,) * rank
    base = tuple(1 if i % 2 == 0 else 2 for i in range(rank))
    axes = tuple(range(0, rank, 2))
    a = np.arange(np.prod(base), dtype=np.float32).reshape(base)
    a = (a + 1j * (a + 1)).astype(np.complex64)
    expected = np.broadcast_to(a, shape)
    with jt.no_grad():
        x = jt.array(a).broadcast(shape).contiguous().sync()
        _bits(x, expected)
        np.testing.assert_array_equal(x.sum(axes, keepdims=True).numpy(),
                                      expected.sum(axis=axes, keepdims=True))
        np.testing.assert_array_equal(jt.cumsum(x, dim=-3).numpy(), expected.cumsum(axis=-3))


def test_invalid_permutation_and_empty():
    with jt.no_grad():
        x = jt.array(np.empty((2,) * 8 + (0,), np.complex64))
        assert tuple(x.permute(list(range(8, -1, -1))).contiguous().shape) == (0,) + (2,) * 8
        with pytest.raises(RuntimeError):
            x.permute(list(range(8)) + [0])
        with pytest.raises(IndexError):
            x.permute(list(range(8)) + [9])
