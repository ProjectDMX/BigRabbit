# Component tests

Run from the repository root after [building the native extensions](../../../docs/install.md#install-from-source).
Use `CUDA_VISIBLE_DEVICES` to select a GPU. Tests that need CUDA skip on CPU-only hosts.

```bash
export PYTHONPATH="$PWD/python"
T=tests/integration/component_contracts
python -m pytest -q "$T"
```

The suite covers tensor precision, cache admission and recurrent checkpoints.
To check the installed CPU expert library directly, run
`python "$T/test_abi_contract.py"`.

To compare cache-hit latency across builds, use the same idle GPU and pool layout
for both runs. Choose `split` for two pools or `single` for one.

```bash
python "$T/bench_cache_hit.py" --label "$(git rev-parse --short HEAD)" --pools split
```
