from __future__ import annotations

import importlib.util
import os
import platform
import sysconfig
from pathlib import Path

import torch
from setuptools import Extension, setup
from setuptools.command.build_clib import build_clib
from torch.utils.cpp_extension import BuildExtension, CUDA_HOME, CppExtension, CUDAExtension


ROOT = Path(__file__).parent


def _toolchain():
    path = ROOT / "python" / "bigrabbit" / "kernel" / "_toolchain.py"
    spec = importlib.util.spec_from_file_location("_bigrabbit_toolchain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cuda_runtime_paths() -> tuple[list[str], list[str]]:
    if CUDA_HOME is None:
        raise RuntimeError(
            "CUDA_HOME is required to build bigrabbit.kernel._pinned_tensor "
            "because it links against the CUDA runtime API."
        )
    cuda_home = Path(CUDA_HOME)
    library_dirs = [str(cuda_home / "lib64")]
    if (cuda_home / "lib").exists():
        library_dirs.append(str(cuda_home / "lib"))
    return [str(cuda_home / "include")], library_dirs


def _release_gencode_flags(arches: str) -> list[str]:
    # A set TORCH_CUDA_ARCH_LIST (e.g. a dev build for the local GPU) wins; explicit
    # -gencode flags stop torch from adding its own.
    if os.getenv("TORCH_CUDA_ARCH_LIST"):
        return []
    ccs = [arch.replace(".", "") for arch in arches.split()]
    return [f"-gencode=arch=compute_{cc},code=sm_{cc}" for cc in ccs] + [
        f"-gencode=arch=compute_{ccs[-1]},code=compute_{ccs[-1]}"
    ]


cuda_include_dirs, cuda_library_dirs = _cuda_runtime_paths()
toolchain = _toolchain()
toolchain.check_nvcc_matches_torch()
NOWAG_CSRC = Path("python/bigrabbit/kernel/nowag/csrc")
DMI_CSRC = Path("python/bigrabbit/third_party/dmi")
TORCH_NVIDIA = Path(torch.__file__).resolve().parent.parent / "nvidia"

# ggml-cpu's row kernels for GGUF experts on the CPU MoE executor: one module per x86 variant of llama.cpp's
# GGML_CPU_ALL_VARIANTS, bigrabbit.kernel.ggml_cpu._<variant>; ggml_cpu.select() imports the best one this CPU runs.
# Each module's entry is built without the variant's ISA flags so that check is safe on any CPU.
GGML_DIR = "python/bigrabbit/kernel/csrc/ggml"
GGML_CPU = platform.machine().lower() in ("x86_64", "amd64")
_HASWELL = ("SSE42", "AVX", "F16C", "FMA", "AVX2", "BMI2")
GGML_CPU_VARIANTS = {
    "x64": (),
    "sse42": ("SSE42",),
    "sandybridge": ("SSE42", "AVX"),
    "ivybridge": ("SSE42", "AVX", "F16C"),
    "piledriver": ("SSE42", "AVX", "F16C", "FMA"),
    "haswell": _HASWELL,
    "skylakex": (*_HASWELL, "AVX512"),
    "cannonlake": (*_HASWELL, "AVX512", "AVX512_VBMI"),
    "cascadelake": (*_HASWELL, "AVX512", "AVX512_VNNI"),
    "icelake": (*_HASWELL, "AVX512", "AVX512_VBMI", "AVX512_VNNI"),
    "cooperlake": (*_HASWELL, "AVX512", "AVX512_VNNI", "AVX512_BF16"),
    "zen4": (*_HASWELL, "AVX512", "AVX512_VBMI", "AVX512_VNNI", "AVX512_BF16"),
    "alderlake": (*_HASWELL, "AVX_VNNI"),
    "sapphirerapids": (*_HASWELL, "AVX512", "AVX512_VBMI", "AVX512_VNNI", "AVX512_BF16", "AMX_TILE", "AMX_INT8"),
}
_GGML_GCC_FLAGS = {
    "SSE42": ["-msse4.2"], "F16C": ["-mf16c"], "FMA": ["-mfma"], "BMI2": ["-mbmi2"], "AVX": ["-mavx"], "AVX2": ["-mavx2"],
    "AVX_VNNI": ["-mavxvnni"], "AVX512": ["-mavx512f", "-mavx512cd", "-mavx512vl", "-mavx512dq", "-mavx512bw"],
    "AVX512_VBMI": ["-mavx512vbmi"], "AVX512_VNNI": ["-mavx512vnni"], "AVX512_BF16": ["-mavx512bf16"],
    "AMX_TILE": ["-mamx-tile"], "AMX_INT8": ["-mamx-int8"],
}


def _ggml_cpu_targets() -> tuple[list, list, dict[str, list[str]]]:
    """(build_clib libraries, variant modules, the static libraries each module links in link order)."""
    if not GGML_CPU:
        return [], [], {}
    cflags = ["-O3", "-fPIC", "-fvisibility=hidden", "-DNDEBUG"]
    build = {
        "include_dirs": [f"{GGML_DIR}/include", f"{GGML_DIR}/src", f"{GGML_DIR}/ggml-cpu", GGML_DIR],
        "obj_deps": {"": sorted(str(p.relative_to(ROOT)) for d in ("include", "src", "ggml-cpu", "bigrabbit") for p in (ROOT / GGML_DIR / d).rglob("*.h"))},
    }
    # ggml-base, built once without ISA flags; arch/x86/quants.c calls its quantize_row_*_ref
    libraries = [("bigrabbit_ggml_base", {"sources": [f"{GGML_DIR}/src/ggml-quants.c"], "cflags": [*cflags, "-std=c11"], **build})]
    modules, module_libs = [], {}
    for variant, feats in GGML_CPU_VARIANTS.items():
        # ISA flags and macros as upstream's ggml-cpu/CMakeLists.txt sets them; the macros also tell cpu-feats.cpp what to check
        flags = [f for feat in feats for f in _GGML_GCC_FLAGS[feat]]
        defines = [f"-DGGML_{feat}" for feat in feats]
        libraries += [
            (f"bigrabbit_ggml_cpu_{variant}", {
                "sources": [f"{GGML_DIR}/ggml-cpu/quants.c", f"{GGML_DIR}/ggml-cpu/arch/x86/quants.c", f"{GGML_DIR}/bigrabbit/cpu_kernels.c"],
                "cflags": [*cflags, *flags, *defines, "-std=c11"],
                **build,
            }),
            # the float row kernels; C++, so a library of their own
            (f"bigrabbit_ggml_cpu_vec_{variant}", {"sources": [f"{GGML_DIR}/ggml-cpu/vec.cpp"], "cflags": [*cflags, *flags, *defines, "-std=c++20"], **build}),
        ]
        name = f"bigrabbit.kernel.ggml_cpu._{variant}"
        module_libs[name] = [f"bigrabbit_ggml_cpu_{variant}", f"bigrabbit_ggml_cpu_vec_{variant}", "bigrabbit_ggml_base"]
        modules.append(Extension(
            name=name,
            sources=[f"{GGML_DIR}/bigrabbit/variant_module.cpp"],
            # absolute: ninja compiles from the build directory
            include_dirs=[str(ROOT / d) for d in (*build["include_dirs"], f"{GGML_DIR}/bigrabbit")],
            extra_compile_args=[*cflags, *defines, f"-DBR_GGML_VARIANT={variant}", "-std=c++20"],
        ))
    return libraries, modules, module_libs


ggml_cpu_libraries, ggml_cpu_modules, ggml_cpu_module_libs = _ggml_cpu_targets()


class BuildClib(build_clib):
    def build_libraries(self, libraries):
        # the variants compile the same sources with different flags, so each library gets its own object directory
        build_temp = self.build_temp
        try:
            for lib in libraries:
                self.build_temp = os.path.join(build_temp, lib[0])
                super().build_libraries([lib])
        finally:
            self.build_temp = build_temp


class BuildExt(BuildExtension):
    def build_extensions(self):
        if platform.system() == "Linux":
            # Conda's Python adds its own lib directory to both shared link commands.
            inherited = f"-Wl,-rpath,{sysconfig.get_config_var('LIBDIR')}"
            for linker in (self.compiler.linker_so, self.compiler.linker_so_cxx):
                linker[:] = [arg for arg in linker if arg != inherited]
            for ext in self.extensions:
                site = "$ORIGIN/" + "../" * ext.name.count(".")
                if "c10" in ext.libraries:
                    ext.runtime_library_dirs.append(site + "torch/lib")
                if "cudart" in ext.libraries:
                    ext.runtime_library_dirs.append(site + "nvidia/cu13/lib")
        super().build_extensions()

    def run(self):
        # build_ext alone (`setup.py build_ext --inplace`) does not run build_clib
        if self.distribution.has_c_libraries():
            self.run_command("build_clib")
        # build_ext would link every build_clib library into every extension; build_extension adds each module's own
        libraries, self.distribution.libraries = self.distribution.libraries, None
        try:
            super().run()
        finally:
            self.distribution.libraries = libraries

    def build_extension(self, ext):
        # Keep host and CUDA assertion messages independent of the checkout and build environment.
        maps = [f"-ffile-prefix-map={ROOT.absolute()}=.", f"-ffile-prefix-map={Path(torch.__file__).parent}=torch"]
        flags = ext.extra_compile_args
        if isinstance(flags, dict):
            flags["nvcc"].extend(f"-Xcompiler={flag}" for flag in maps)
            flags = flags["cxx"]
        flags.extend(maps)
        if ext.name not in ggml_cpu_module_libs:
            return super().build_extension(ext)
        build_clib_dir = self.get_finalized_command("build_clib").build_clib
        if build_clib_dir not in ext.library_dirs:
            ext.library_dirs.append(build_clib_dir)
        for name in ggml_cpu_module_libs[ext.name]:
            if name not in ext.libraries:
                ext.libraries.append(name)
            lib = os.path.join(build_clib_dir, self.compiler.library_filename(name))
            # relink when only a static library changed
            if lib not in ext.depends:
                ext.depends.append(lib)
        # every variant module compiles the same source, so each gets its own object directory
        build_temp, self.build_temp = self.build_temp, os.path.join(self.build_temp, ext.name)
        try:
            super().build_extension(ext)
        finally:
            self.build_temp = build_temp


setup(
    data_files=[
        (f"share/bigrabbit/{plan.parent}", [str(plan), str(plan.with_name("match.json")),
                                          *map(str, sorted(plan.parent.glob("*.npz")))])
        for plan in sorted(Path("guards").glob("*/plan.json"))
    ],
    libraries=ggml_cpu_libraries,
    ext_modules=[
        CppExtension(
            name="bigrabbit.kernel._pinned_tensor",
            sources=[
                "python/bigrabbit/kernel/csrc/pinned_tensor.cpp",
                "python/bigrabbit/kernel/csrc/prefill_arena.cpp",
            ],
            include_dirs=cuda_include_dirs,
            library_dirs=cuda_library_dirs,
            libraries=["cudart"],
            extra_compile_args=["-O3", "-std=c++17"],
        ),
        # CUDA virtual memory for the shared runtime pool (--runtime-cache-gib).
        CppExtension(
            name="bigrabbit.kernel._vmm",
            sources=[
                "python/bigrabbit/kernel/csrc/vmm.cpp",
            ],
            include_dirs=cuda_include_dirs,
            library_dirs=[*cuda_library_dirs, *(f"{d}/stubs" for d in cuda_library_dirs)],
            libraries=["cuda"],
            extra_compile_args=["-O3", "-std=c++17"],
        ),
        # CPU-compute MoE executor for --moe-backend cpu. Links cudart for the
        # cudaLaunchHostFunc submit/sync graph nodes; the bf16 GEMV microkernels
        # use per-function target attributes (avx512bf16/avx512f) + a runtime
        # __builtin_cpu_supports dispatch, so the single binary stays portable
        # (scalar fallback) -- no global -march is set.
        CppExtension(
            name="bigrabbit.kernel._cpu_moe",
            sources=[
                "python/bigrabbit/kernel/csrc/cpu_moe/cpu_moe_ext.cpp",
            ],
            include_dirs=[*cuda_include_dirs, str(ROOT / GGML_DIR / "bigrabbit")],
            library_dirs=cuda_library_dirs,
            libraries=["cudart"],
            extra_compile_args=["-O3", "-std=c++17", "-pthread"],
        ),
        # Disk-backed lookup-table rows (--host-table-backend disk); io_uring or a pread pool.
        CppExtension(
            name="bigrabbit.kernel._row_store",
            sources=[
                "python/bigrabbit/kernel/csrc/row_store/row_store_ext.cpp",
            ],
            extra_compile_args=["-O3", "-std=c++17", "-pthread"],
            extra_link_args=["-pthread"],
            libraries=["dl"],  # dlopen of libcuda for the stream memops
        ),
        *ggml_cpu_modules,
        CUDAExtension(
            name="bigrabbit.safety._dmi",
            sources=[str(DMI_CSRC / "bindings.cpp"), *sorted(
                str(p) for p in (DMI_CSRC / "ring").iterdir() if p.suffix in (".cpp", ".cu"))],
            include_dirs=[str(ROOT / DMI_CSRC)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20", "-pthread"],
                "nvcc": ["-O2", "-std=c++20", *_release_gencode_flags(toolchain.RELEASE_CUDA_ARCHES)],
            },
        ),
        # NoWAG MoE kernels: prebuilt so a wheel install needs no nvcc. Same sources and
        # flags as the JIT build in kernel/nowag/cuda_ops.py, minus -lineinfo.
        CUDAExtension(
            name="bigrabbit.kernel.nowag._cuda",
            sources=sorted(str(p) for p in NOWAG_CSRC.iterdir() if p.suffix in (".cpp", ".cu")),
            include_dirs=[str(p) for p in sorted(TORCH_NVIDIA.glob("*/include")) if p.is_dir()],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "--compress-mode=size",
                    *_release_gencode_flags(toolchain.RELEASE_CUDA_ARCHES),
                ],
            },
        ),
    ],
    cmdclass={"build_clib": BuildClib, "build_ext": BuildExt.with_options(use_ninja=True)},
)
