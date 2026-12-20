"""Direct nearest-even rounding for independent FP64 numerical references.

PyTorch CPU FP64-to-BF16/FP16 casts can first round to FP32. Quantizing in
exact power-of-two units avoids that extra rounding at target midpoints.
"""

from fractions import Fraction

import torch


FORMATS = {torch.bfloat16: (8, -133), torch.float16: (11, -24), torch.float32: (24, -149)}


def round_to_dtype(values, dtype):
    precision, minimum_exponent = FORMATS[dtype]
    values = values.double()
    _, exponent = torch.frexp(values)
    exponent = (exponent - precision).clamp(min=minimum_exponent)
    unit = torch.ldexp(torch.ones_like(values), exponent)
    rounded = torch.round(values / unit) * unit
    return rounded.to(dtype)


def selfcheck():
    count = 0
    for dtype, (precision, minimum_exponent) in FORMATS.items():
        # Every pair is adjacent in the target format; each midpoint is exact.
        pairs = [(0., 2. ** minimum_exponent),
                 (2. ** minimum_exponent, 2. ** (minimum_exponent + 1)),
                 (1., 1. + 2. ** (1 - precision)),
                 (1. + 2. ** (1 - precision), 1. + 2. ** (2 - precision)),
                 (.5 - 2. ** (-precision - 1), .5)]
        for lower, upper in pairs:
            midpoint = (lower + upper) / 2
            for sign in (-1, 1):
                for direction in (-1, 0, 1):
                    value = torch.tensor(midpoint, dtype=torch.float64)
                    if direction:
                        value = torch.nextafter(value, torch.tensor(direction * float("inf"),
                                                                   dtype=torch.float64))
                    value *= sign
                    exact = Fraction.from_float(value.item())
                    candidates = [sign * lower, sign * upper]
                    distances = [abs(exact - Fraction.from_float(item)) for item in candidates]
                    if distances[0] != distances[1]:
                        expected = candidates[distances.index(min(distances))]
                    else:
                        integer_dtype = torch.int32 if dtype == torch.float32 else torch.int16
                        expected = next(item for item in candidates
                                        if int(torch.tensor(item, dtype=dtype).view(integer_dtype)) % 2 == 0)
                    assert round_to_dtype(value, dtype).double().item() == expected, (
                        dtype, value.item(), expected)
                    count += 1
    value = torch.tensor(0.86132814098482413101, dtype=torch.float64)
    assert round_to_dtype(value, torch.bfloat16).double().item() == .86328125
    print({"direct_rne_checks": count + 1})


if __name__ == "__main__":
    selfcheck()
