#!/usr/bin/env bash
# Install the BigRabbit runtime and matching precompiled kernels for Linux x86-64.
# When sourced from Bash or Zsh, keep installer options, traps and exits out of
# the caller. Only a successful installation should change the caller's PATH.
bash -s -- "${BASH_SOURCE:-$0}" "$@" <<'BIGRABBIT_INSTALL' &&
set -euo pipefail
installer="$1"
shift

# Release builds set these to the publishing repository and tag.
DEFAULT_REPO="ProjectDMX/BigRabbit"
BR_VERSION="0.0.3"

BR_HOME="${BIGRABBIT_HOME:-$HOME/.bigrabbit}"
PY_VERSION="${BIGRABBIT_PY_VERSION:-3.12}"
BIN_DIR="${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}"
ENV_DIR="${BIGRABBIT_ENV_DIR:-$HOME/.config/environment.d}"
WHEEL="${BIGRABBIT_WHEEL:-}"
KERNEL_CACHE_WHEEL="${BIGRABBIT_KERNEL_CACHE_WHEEL:-}"
ASSUME_YES="${BIGRABBIT_ASSUME_YES:-0}"
usage() {
  cat <<'USAGE'
usage: install.sh [--yes]
  source ./install.sh --yes   make br available in this Bash or Zsh session
  -y, --yes   install uv if missing, without asking
  Selects explicit wheels, a sibling dist/ bundle, a source checkout, or the
  matching GitHub Release, in that order. Run br start to pick a model.
environment:
  BIGRABBIT_REPO                GitHub owner/repo for standalone downloads
  BIGRABBIT_WHEEL               runtime wheel, local path or URL
  BIGRABBIT_KERNEL_CACHE_WHEEL  kernel-cache wheel (auto-detected next to local runtime)
  BIGRABBIT_HOME                install root (default ~/.bigrabbit)
  BIGRABBIT_BIN_DIR             where br and bootstrapped uv go (default ~/.local/bin)
  BIGRABBIT_ENV_DIR             where to write 50-bigrabbit.conf (default ~/.config/environment.d)
  BIGRABBIT_KERNEL_CACHE_SPECS  kernels to prebuild in a source checkout (default all)
  BIGRABBIT_KEEP_VERSIONS       opt-in: after a successful switch, keep at most
                                this many environments under venvs/ (the current
                                one and any with running processes are never
                                deleted). Unset keeps the previous behavior.
USAGE
}
for _arg in "$@"; do
  case "$_arg" in
    -y|--yes) ASSUME_YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$_arg" >&2; usage >&2; exit 2 ;;
  esac
done

# Colorize only when stdout is a real terminal — piped output (e.g. a GUI installer) stays
# clean text instead of showing raw ANSI escapes.
if [ -t 1 ]; then
  C_CYAN=$'\033[1;36m'; C_YELLOW=$'\033[1;33m'; C_RED=$'\033[1;31m'; C_GREEN=$'\033[1;32m'; C_RESET=$'\033[0m'
else
  C_CYAN=''; C_YELLOW=''; C_RED=''; C_GREEN=''; C_RESET=''
fi
say()  { printf '%s==>%s %s\n' "$C_CYAN" "$C_RESET" "$*"; }
warn() { printf '%s[warn]%s %s\n' "$C_YELLOW" "$C_RESET" "$*" >&2; }
die()  { printf '%s[error]%s %s\n' "$C_RED" "$C_RESET" "$*" >&2; exit 1; }

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "BigRabbit requires Linux x86-64."
if ! command -v "${CC:-cc}" >/dev/null && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
  die "Triton needs a C compiler. Install build-essential on Ubuntu, then retry."
fi

infer_kernel_cache_wheel() {
  [ -z "$KERNEL_CACHE_WHEEL" ] || return 0
  case "$WHEEL" in
    http://*|https://*) return 0 ;;
  esac
  [ -e "$WHEEL" ] || return 0

  local wheel_dir candidate found count
  wheel_dir="$(cd "$(dirname "$WHEEL")" && pwd -P)"
  found=""
  count=0
  for candidate in "$wheel_dir"/bigrabbit_kernel_cache-*.whl "$wheel_dir"/bigrabbit-kernel-cache-*.whl; do
    [ -f "$candidate" ] || continue
    found="$candidate"
    count=$((count + 1))
  done

  if [ "$count" -gt 1 ]; then
    die "multiple bigrabbit kernel-cache wheels found next to $WHEEL — set BIGRABBIT_KERNEL_CACHE_WHEEL explicitly."
  fi
  if [ "$count" -eq 1 ]; then
    KERNEL_CACHE_WHEEL="$found"
    say "auto-detected kernel-cache wheel: $KERNEL_CACHE_WHEEL"
  fi
}

build_from_repo_if_needed() {
  [ -n "$WHEEL" ] && return 0
  local builder out_dir rt kc
  builder="$script_dir/scripts/build-release-wheels.sh"
  [ -f "$builder" ] || return 0

  out_dir="$script_dir/dist"
  say "no wheel given — source fallback builds unstamped dev wheels in $script_dir (compiles CUDA kernels; may take a while) ..."
  # The builder runs without build isolation, so a fresh clone needs its build venv first.
  # uv may live only in $BIN_DIR (just bootstrapped), so put it on the builder's PATH.
  PATH="$(dirname "$UV"):$PATH" bash "$script_dir/scripts/prepare-build-venv.sh" \
    "$PY_VERSION" "$BR_HOME/build-venv"
  # Unstamped by default: this path serves tarball checkouts (no .git) and dev trees
  # (often dirty), where the release stamp's clean-git requirement would turn a working
  # install into a die -- and a wheel installed from a local path has no URL-cache
  # staleness to defend against. BIGRABBIT_BUILD_NO_STAMP=0 forces a stamp anyway.
  PATH="$(dirname "$UV"):$PATH" BIGRABBIT_BUILD_PYTHON="$BR_HOME/build-venv/bin/python" \
    BIGRABBIT_BUILD_OUT_DIR="$out_dir" BIGRABBIT_BUILD_NO_STAMP="${BIGRABBIT_BUILD_NO_STAMP:-1}" bash "$builder"

  rt="$(ls -t "$out_dir"/bigrabbit-*.whl 2>/dev/null | head -1)" || true
  [ -n "$rt" ] || die "build finished but no bigrabbit-*.whl found in $out_dir"
  WHEEL="$rt"
  say "built runtime wheel: $WHEEL"
  if [ -z "$KERNEL_CACHE_WHEEL" ]; then
    kc="$(ls -t "$out_dir"/bigrabbit_kernel_cache-*.whl 2>/dev/null | head -1)" || true
    if [ -n "$kc" ]; then
      KERNEL_CACHE_WHEEL="$kc"
      say "built kernel-cache wheel: $KERNEL_CACHE_WHEEL"
    fi
  fi
}

# A prebuilt bundle may ship the wheels in ./dist next to this script.
find_bundled_wheel() {
  [ -z "$WHEEL" ] || return 0
  local dist rt
  dist="$script_dir/dist"
  [ -d "$dist" ] || return 0
  rt="$(ls -t "$dist"/bigrabbit-*.whl 2>/dev/null | grep -Ev 'bigrabbit[_-]kernel[_-]cache-' | head -1)" || true
  if [ -n "$rt" ]; then
    WHEEL="$rt"
    say "found bundled runtime wheel: $WHEEL"
  fi
}

# --- 1. uv (bootstrap into the install tree when absent) -------------------
if command -v uv >/dev/null 2>&1; then
  UV="$(command -v uv)"
else
  # Installing uv is a system side-effect — require consent unless --yes.
  if [ "$ASSUME_YES" != 1 ]; then
    if (: </dev/tty) 2>/dev/null; then
      printf '%suv is not installed. Install it into %s (astral.sh)? [y/N] %s' "$C_YELLOW" "$BIN_DIR" "$C_RESET" >/dev/tty
      # -t 60: if /dev/tty exists but nobody answers (odd CI/automation), decline instead of
      # blocking forever. Interactive users have plenty of time to type y.
      read -r -t 60 _ans </dev/tty || _ans=''
      case "$_ans" in [yY]*) ;; *) die "declined — install uv from https://docs.astral.sh/uv/ and re-run, or pass --yes." ;; esac
    else
      die "no terminal: pass --yes to accept the defaults (uv is missing and would be installed into $BIN_DIR)."
    fi
  fi
  command -v curl >/dev/null 2>&1 || die "need curl to bootstrap uv."
  say "bootstrapping uv into $BIN_DIR ..."
  mkdir -p "$BIN_DIR"
  curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$BIN_DIR" sh
  UV="$BIN_DIR/uv"
  [ -x "$UV" ] || die "uv bootstrap failed. Install uv from https://docs.astral.sh/uv/ and re-run."
fi
say "uv $("$UV" --version | awk '{print $2}')"

# Only a local installer can have an adjacent bundle or checkout.
if [[ -f "$installer" ]]; then
  script_dir="$(cd "$(dirname "$installer")" && pwd -P)"
  find_bundled_wheel
  build_from_repo_if_needed
fi
if [[ -z "$WHEEL" ]]; then
  release="https://github.com/${BIGRABBIT_REPO:-$DEFAULT_REPO}/releases/download/v$BR_VERSION"
  cp_tag="cp${PY_VERSION//./}"
  WHEEL="$release/bigrabbit-$BR_VERSION-$cp_tag-$cp_tag-linux_x86_64.whl"
  KERNEL_CACHE_WHEEL="${KERNEL_CACHE_WHEEL:-$release/bigrabbit_kernel_cache-$BR_VERSION+cu130-py3-none-linux_x86_64.whl}"
fi
infer_kernel_cache_wheel
[ -n "$KERNEL_CACHE_WHEEL" ] || die "no kernel-cache wheel to install — set BIGRABBIT_KERNEL_CACHE_WHEEL to a local path or URL."

# --- 2. NVIDIA driver + CUDA toolkit -----------------------------------------
# CUDA major the kernel-cache wheel was built for, from its +cuNNN tag
# (cu130 -> 13; the stamped form +cu130.g<sha> parses the same). Empty when absent.
wheel_cuda_major() {
  case "$KERNEL_CACHE_WHEEL" in
    *+cu[0-9]*)
      local tag="${KERNEL_CACHE_WHEEL##*+cu}"
      tag="${tag%%[!0-9]*}"
      printf '%s' "${tag%?}"
      ;;
  esac
}

if command -v nvidia-smi >/dev/null 2>&1; then
  say "GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
else
  warn "nvidia-smi not found — the runtime needs an NVIDIA GPU + CUDA-capable driver."
fi
if command -v nvcc >/dev/null 2>&1; then
  NVCC_RELEASE="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
  say "nvcc $NVCC_RELEASE (${CUDA_HOME:-toolkit found})"
  WANT_CUDA_MAJOR="$(wheel_cuda_major)"
  if [ -n "$WANT_CUDA_MAJOR" ] && [ "${NVCC_RELEASE%%.*}" != "$WANT_CUDA_MAJOR" ]; then
    warn "nvcc $NVCC_RELEASE does not match this install's CUDA $WANT_CUDA_MAJOR.x stack:"
    warn "JIT-built kernels would link libcudart.so.${NVCC_RELEASE%%.*}, which this venv"
    warn "cannot load. Install a CUDA $WANT_CUDA_MAJOR.x toolkit if you need the JIT fallback."
  fi
else
  warn "nvcc (CUDA toolkit) not found. Prebuilt kernel-cache coverage should handle"
  warn "common kernels, but uncovered variants or cache mismatches will fail without"
  warn "nvcc on PATH / CUDA_HOME set."
fi

# Python entry points embed their absolute interpreter path. Build in place
# and switch only the br link after both packages pass the checks.
mkdir -p "$BR_HOME/venvs" "$BIN_DIR" "$ENV_DIR"
BR_HOME="$(cd "$BR_HOME" && pwd -P)"
BIN_DIR="$(cd "$BIN_DIR" && pwd -P)"
VENV="$(mktemp -d "$BR_HOME/venvs/$BR_VERSION.XXXXXXXX")"
stage=""
cleanup() {
  if [[ -n "$stage" ]]; then rm -r -- "$stage"; fi
  if [[ -n "$VENV" ]]; then rm -r -- "$VENV"; fi
}
trap cleanup EXIT
say "creating venv at $VENV (python $PY_VERSION) ..."
"$UV" venv "$VENV" --python "$PY_VERSION"

# PyPI's torch 2.11.0 is the same cu130 build the pytorch index serves; the explicit
# indexes pin provenance to the cu130 channels. sglang-kernel 0.4.5 comes from PyPI (a
# CUDA 13 build): the sglang cu130 index lists its wheel twice with two different hashes. `unsafe-best-match`
# is needed because the pytorch index also mirrors stale copies of common deps (e.g.
# packaging<=24.1) that would shadow PyPI under uv's first-index strategy; all indexes
# here are trusted. [tool.uv.sources] does not survive into a built wheel, so the
# indexes it names must be repeated below.
INSTALL_WHEELS=(
  "${WHEEL}[accel]"
  "$KERNEL_CACHE_WHEEL"
)
CU_INDEX_ARGS=(
  --index-strategy unsafe-best-match
  --extra-index-url https://download.pytorch.org/whl/cu130
  --extra-index-url https://flashinfer.ai/whl
  --extra-index-url https://flashinfer.ai/whl/cu130
)
say "installing $WHEEL + accel (flashinfer prebuilt + sglang-kernel) + $KERNEL_CACHE_WHEEL ..."
"$UV" pip install --python "$VENV" \
  --refresh-package bigrabbit --refresh-package bigrabbit-kernel-cache \
  "${CU_INDEX_ARGS[@]}" "${INSTALL_WHEELS[@]}"
FI_VERSION="$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))')" \
  || die "flashinfer-python is missing after installing ${WHEEL}[accel]."
"$UV" pip install --python "$VENV" "${CU_INDEX_ARGS[@]}" \
  "flashinfer-cubin==$FI_VERSION" "flashinfer-jit-cache==$FI_VERSION"

BR_BIN="$VENV/bin/br"
[ -x "$BR_BIN" ] || die "install finished but $BR_BIN is missing."
"$UV" pip check --python "$VENV"
"$BR_BIN" --help >/dev/null || die "br failed its startup check."

stage="$(mktemp -d "$BIN_DIR/.bigrabbit.XXXXXXXX")"
ln -s "$BR_BIN" "$stage/br"
printf 'BIGRABBIT_BR_BIN="%s"\n' "$BIN_DIR/br" > "$ENV_DIR/50-bigrabbit.conf"
mv -T "$stage/br" "$BIN_DIR/br"
VENV=""

# Opt-in version retention: only when BIGRABBIT_KEEP_VERSIONS is set does the
# installer prune old environments after the switch succeeds. The default path
# (every environment kept, switch as before) is unchanged. Runs after mv -T so
# the registry records the new environment as current and never deletes it.
KEEP_VERSIONS="${BIGRABBIT_KEEP_VERSIONS:-}"
if [ -n "$KEEP_VERSIONS" ]; then
  [[ "$KEEP_VERSIONS" =~ ^[0-9]+$ ]] || die "BIGRABBIT_KEEP_VERSIONS must be a non-negative integer, got '$KEEP_VERSIONS'."
  "$BR_BIN" versions scan >/dev/null || warn "version registry scan failed; retention skipped for this install."
  "$BR_BIN" versions prune --keep "$KEEP_VERSIONS" --yes || warn "version prune failed; old environments were left in place."
fi

say "BigRabbit installed"
BIGRABBIT_INSTALL
if [[ " $* " != *" --help "* && " $* " != *" -h "* ]]; then
  if [[ "${BASH_SOURCE:-$0}" != "$0" || "${ZSH_EVAL_CONTEXT:-}" == *:file ]]; then
    if [[ ":$PATH:" != *":${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}:"* ]]; then
      export PATH="${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}:$PATH"
    fi
  fi
  if [[ ":$PATH:" == *":${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}:"* ]]; then
    echo "Run: br start"
  else
    printf 'Run: %q start\n' "${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}/br"
    printf 'To use br from this shell: export PATH=%q:$PATH\n' "${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}"
  fi
fi
