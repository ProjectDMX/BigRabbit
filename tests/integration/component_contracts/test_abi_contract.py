"""ABI admission through replaceable external extension capabilities.

Also runnable directly against an installed extension or a supplied shared
library: python test_abi_contract.py [--extension PATH --expected-version 5].
"""
import importlib
import sys
import types

import pytest

import bigrabbit.kernel as kernel
from bigrabbit.moe.cpu_executor import compiled_extension_supports, require_compiled_support


FORMATS = ["nvfp4", "nowag", "gguf:Q4_K:Q5_1"]


def extension(version=6):
    module = types.ModuleType("bigrabbit.kernel._cpu_moe")
    if version is not None:
        module.executor_interface_version = version
    module.max_weight_format_id = lambda: 5
    module.max_generic_act_id = lambda: 2
    module.generic_act_limit = True
    return module


def install(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "bigrabbit.kernel._cpu_moe", module)
    monkeypatch.setattr(kernel, "_cpu_moe", module, raising=False)


def assert_rebuild_required(quant_format, activation_limit):
    assert compiled_extension_supports("silu", quant_format, activation_limit) is False
    with pytest.raises(RuntimeError) as error:
        require_compiled_support("silu", quant_format, activation_limit)
    message = str(error.value)
    assert "rebuild" in message.lower()
    assert "setup.py build_ext --inplace" in message


@pytest.mark.parametrize("quant_format", FORMATS)
@pytest.mark.parametrize("activation_limit", [None, 7.0])
def test_version_six_accepts_supported_formats_and_clip(monkeypatch, quant_format, activation_limit):
    install(monkeypatch, extension())
    assert compiled_extension_supports("silu", quant_format, activation_limit) is True
    assert require_compiled_support("silu", quant_format, activation_limit) is None


@pytest.mark.parametrize("version", [None, 5, 7, "6"])
@pytest.mark.parametrize("quant_format", FORMATS)
@pytest.mark.parametrize("activation_limit", [None, 7.0])
def test_incompatible_abi_is_rejected_before_use(monkeypatch, version, quant_format, activation_limit):
    install(monkeypatch, extension(version))
    assert_rebuild_required(quant_format, activation_limit)


def test_default_format_also_checks_version(monkeypatch):
    install(monkeypatch, extension())
    assert compiled_extension_supports("silu") is True
    install(monkeypatch, extension(5))
    assert compiled_extension_supports("silu") is False


def test_clipping_requires_extension_capability(monkeypatch):
    module = extension()
    module.generic_act_limit = False
    install(monkeypatch, module)
    assert_rebuild_required("nvfp4", 7.0)


@pytest.mark.parametrize("quant_format", FORMATS)
def test_quantized_weights_require_format_capability(monkeypatch, quant_format):
    module = extension()
    module.max_weight_format_id = lambda: 0
    install(monkeypatch, module)
    assert_rebuild_required(quant_format, None)


def check_actual_native():
    import argparse
    import importlib.util
    import json

    parser = argparse.ArgumentParser(description="Check the installed or explicitly selected native extension ABI.")
    parser.add_argument("--extension", help="Path to a real _cpu_moe shared library")
    parser.add_argument("--expected-version", type=int, default=6)
    arguments = parser.parse_args()
    name = "bigrabbit.kernel._cpu_moe"
    if arguments.extension:
        spec = importlib.util.spec_from_file_location(name, arguments.extension)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
        setattr(kernel, "_cpu_moe", module)
    else:
        module = importlib.import_module(name)
    version = module.executor_interface_version
    assert version == arguments.expected_version
    if version == 6:
        assert module.max_weight_format_id() >= 5
        assert module.max_generic_act_id() >= 2
        assert module.generic_act_limit is True
        for quant_format in FORMATS:
            for limit in (None, 7.0):
                assert compiled_extension_supports("silu", quant_format, limit) is True
                assert require_compiled_support("silu", quant_format, limit) is None
    else:
        for quant_format in FORMATS:
            assert_rebuild_required(quant_format, 7.0)
    print(json.dumps({"extension": module.__file__, "version": version, "accepted": version == 6}))


if __name__ == "__main__":
    check_actual_native()
