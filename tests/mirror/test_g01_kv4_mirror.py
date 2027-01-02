#!/usr/bin/env python3
"""Mirror test for the G01 int4 KV codec (marker MARKER_g01_20261231_c3).

Runs on plain ``python3`` + numpy -- no torch, no GPU, no pytest. It exercises the CPU
reference codec ``python/bigrabbit/quant/kv_int4_ref.py`` (loaded by file path, so the
torch package is never imported), which is the correctness ground truth for the Triton
store/restore in ``python/bigrabbit/kernel/triton/kv_int4.py``:

* round-trip of synthetic tensors within the analytic bound (quantization step / 2),
* edges: all-zero rows (scale 1, never 0), saturation (codes never leave [-7, 7]),
* packing symmetry: byte <-> nibble interleave is a bijection over the full code range,
* nibble order: low nibble = even head_dim index,
* scale storage is exactly BF16-representable,
* test-the-test: a deliberately corrupted scale (and a corrupted byte) MUST be caught
  by the bound assertion -- proving the check has detection power.

GPU parity (Triton kernel vs this reference, element-wise; end-to-end needle smoke) is
SKIPPED on this machine and belongs to the orchestrator's maintenance-window phase.
Exit code 0 = all checks pass, 1 = any failure.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
REF_PATH = ROOT / "python" / "bigrabbit" / "quant" / "kv_int4_ref.py"

_spec = importlib.util.spec_from_file_location("kv_int4_ref", REF_PATH)
if _spec is None or _spec.loader is None:
    print(f"FAIL: cannot load reference codec from {REF_PATH}")
    sys.exit(1)
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

# float32 division + round-half-even + the bf16 product cast leave ~2**-22 relative slack
# on top of the exact step/2 bound; far below any real error.
SLACK = 1.0 + 2.0**-20


def _bf16(x: np.ndarray) -> np.ndarray:
    """Mimic a bf16 KV tensor: values exactly representable in BF16."""
    return ref.to_bf16(np.asarray(x, dtype=np.float32))


def _check_within_bound(x: np.ndarray, decoded: np.ndarray, scale: np.ndarray, label: str) -> None:
    err = np.abs(decoded.astype(np.float32) - x.astype(np.float32))
    bound = np.broadcast_to(
        (ref.scale_error_bound(scale) * SLACK)[..., None] + 1e-30, err.shape)
    if bool(np.any(err > bound)):
        first = int(np.flatnonzero((err > bound).reshape(-1))[0])
        raise AssertionError(
            f"{label}: round-trip error exceeds the analytic bound step/2 "
            f"(first violation at flat element {first}: err {err.reshape(-1)[first]:.6g} "
            f"vs bound {bound.reshape(-1)[first]:.6g})"
        )


def test_to_bf16() -> None:
    x = np.array([0.0, 1.0, -1.0, 0.5, 1.0 + 2**-7, 3.14159265, 1e-30, -1e30], dtype=np.float32)
    out = ref.to_bf16(x)
    bits = np.ascontiguousarray(out).view(np.uint32)
    assert not np.any(bits & np.uint32(0xFFFF)), "to_bf16 output is not BF16-representable"
    # round-to-nearest-even: the tie 1 + 2**-8 (midpoint of [1, 1+2**-7]) goes to 1.0,
    # and 1 + 3*2**-8 (midpoint of [1+2**-7, 1+2**-6]) goes to the even mantissa 1+2**-6
    assert ref.to_bf16(np.array([1.0 + 2**-8], dtype=np.float32))[0] == 1.0
    assert ref.to_bf16(np.array([1.0 + 3 * 2**-8], dtype=np.float32))[0] == 1.0 + 2**-6
    assert np.array_equal(ref.to_bf16(out), out), "to_bf16 is not idempotent"
    assert np.all(np.abs(out.astype(np.float64) - x.astype(np.float64)) <= np.abs(x) * 2**-7 + 1e-45)


def test_roundtrip_random() -> None:
    rng = np.random.default_rng(20261231)
    for shape in [(1, 4, 128), (17, 2, 64), (64, 8, 128), (3, 1, 2)]:
        x = _bf16(rng.normal(0.0, 1.0, shape).astype(np.float32))
        packed, scale = ref.quantize_kv_int4(x)
        assert packed.dtype == np.uint8 and packed.shape == (*shape[:-1], shape[-1] // 2)
        assert scale.shape == shape[:-1]
        decoded = ref.dequantize_kv_int4(packed, scale)
        _check_within_bound(x, decoded, scale, f"random {shape}")


def test_roundtrip_structured() -> None:
    # Spikes, near-zeros and one exactly-representable pattern: bounds must hold where
    # the dynamic range within a head row is extreme.
    x = np.zeros((2, 3, 64), dtype=np.float32)
    x[0, 0, 7] = 5.0
    x[0, 1, :] = np.linspace(-1e-3, 1e-3, 64)
    x[1, 2, ::2] = 100.0
    x[1, 2, 1::2] = -100.0
    x = _bf16(x)
    packed, scale = ref.quantize_kv_int4(x)
    decoded = ref.dequantize_kv_int4(packed, scale)
    _check_within_bound(x, decoded, scale, "structured")
    # The all-zero head rows keep scale 1 and decode to exact zeros.
    assert scale[0, 2] == 1.0
    assert np.all(decoded[0, 2] == 0.0)


def test_zero_scale_edge() -> None:
    x = np.zeros((4, 2, 8), dtype=np.float32)
    packed, scale = ref.quantize_kv_int4(x)
    assert np.all(scale == 1.0), "all-zero rows must store scale 1, never 0"
    assert np.all(packed == 0)
    assert np.all(ref.dequantize_kv_int4(packed, scale) == 0.0)
    # A (corrupt) zero scale decodes to zeros without NaN/Inf.
    out = ref.dequantize_kv_int4(np.full((2, 4), 0xA5, dtype=np.uint8), np.zeros(2, np.float32))
    assert np.all(out == 0.0) and np.all(np.isfinite(out))


def test_saturation() -> None:
    rng = np.random.default_rng(7)
    x = _bf16((rng.normal(0.0, 1.0, (5, 2, 64)) * 1e4).astype(np.float32))
    x[0, 0, 0] = np.float32(1e30)  # extreme dynamic range: scale huge, codes clamped
    packed, scale = ref.quantize_kv_int4(x)
    codes = ref.decode_codes(packed)
    assert codes.min() >= -7 and codes.max() <= 7, "codes escaped the clamped symmetric range"
    assert not np.any(codes == -8), "clamp must keep codes in [-7, 7], never the -8 extreme"
    _check_within_bound(x, ref.dequantize_kv_int4(packed, scale), scale, "saturation")
    # The stored scale is exactly BF16(amax / 7).
    amax = np.max(np.abs(x), axis=-1).astype(np.float32)
    assert np.array_equal(scale, ref.to_bf16(amax / np.float32(7.0)))


def test_scale_is_bf16() -> None:
    rng = np.random.default_rng(11)
    _, scale = ref.quantize_kv_int4(_bf16(rng.normal(0.0, 3.0, (9, 4, 128)).astype(np.float32)))
    bits = np.ascontiguousarray(scale).view(np.uint32)
    assert not np.any(bits & np.uint32(0xFFFF)), "stored scale is not BF16-representable"


def test_pack_unpack_symmetry() -> None:
    # Exhaustive bijection over every byte and every representable code.
    every_byte = np.arange(256, dtype=np.uint8).reshape(128, 2)
    codes = ref.decode_codes(every_byte)
    assert codes.min() == -8 and codes.max() == 7
    assert np.array_equal(ref.encode_codes(codes), every_byte), "byte -> code -> byte is not the identity"
    every_code = np.arange(-8, 8, dtype=np.int32).reshape(1, 16)
    packed = ref.encode_codes(every_code)
    assert np.array_equal(ref.decode_codes(packed), every_code), "code -> byte -> code is not the identity"
    # Low nibble = even head_dim index, high nibble = odd: code [1, -2] packs to 0xE1.
    assert ref.encode_codes(np.array([[1, -2]], dtype=np.int32))[0, 0] == 0xE1


def test_test_corrupted_scale() -> None:
    """The bound assertion must FAIL on a deliberately corrupted scale -- otherwise the
    round-trip tests above prove nothing."""
    rng = np.random.default_rng(3)
    x = _bf16(rng.normal(0.0, 1.0, (8, 2, 64)).astype(np.float32))
    packed, scale = ref.quantize_kv_int4(x)
    _check_within_bound(x, ref.dequantize_kv_int4(packed, scale), scale, "corruption-test baseline")
    corrupted_scale = (scale * np.float32(2.0)).astype(np.float32)
    try:
        _check_within_bound(x, ref.dequantize_kv_int4(packed, corrupted_scale), scale, "corrupted scale")
    except AssertionError:
        return  # detected: the test has power
    raise AssertionError("test-the-test FAILED: a doubled scale was NOT detected")


def test_test_corrupted_byte() -> None:
    """Zeroing the byte that holds the largest magnitude must also be detected."""
    rng = np.random.default_rng(5)
    x = _bf16(rng.normal(0.0, 1.0, (8, 2, 64)).astype(np.float32))
    packed, scale = ref.quantize_kv_int4(x)
    pos = np.unravel_index(int(np.argmax(np.abs(x))), x.shape)
    corrupted = packed.copy()
    corrupted[pos[:-1] + (pos[-1] // 2,)] = 0
    try:
        _check_within_bound(x, ref.dequantize_kv_int4(corrupted, scale), scale, "corrupted byte")
    except AssertionError:
        return
    raise AssertionError("test-the-test FAILED: a zeroed byte was NOT detected")


def main() -> int:
    tests = [
        test_to_bf16,
        test_roundtrip_random,
        test_roundtrip_structured,
        test_zero_scale_edge,
        test_saturation,
        test_scale_is_bf16,
        test_pack_unpack_symmetry,
        test_test_corrupted_scale,
        test_test_corrupted_byte,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 - a crash is a failure too
            failed += 1
            print(f"FAIL {test.__name__}: unexpected {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
