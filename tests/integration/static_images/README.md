# Static image tests

Start an idle [vision-capable server](../../../docs/models.md#static-images).
Run the client on the serving host with pytest, requests and Pillow 10.1 or later.
It reads the model ID from `/v1/models`.

```bash
T=tests/integration/static_images
export BR_IMAGE_URL=http://127.0.0.1:1919
python -m pytest -q "$T/api_cases.py"
```

For a server launched with `--text-model-only`, run
`python -m pytest -q "$T/no_vision_cases.py"` instead.

## Choose a server configuration

Run individual cases with `python -m pytest -q "$T/runtime_cases.py::<case>"`.

| Case | Server setup |
| --- | --- |
| `test_image_larger_than_prefill_tile` | Set `--max-prefill-length 128` on the server and export `BR_IMAGE_TILE=128` on the client. |
| `test_radix_reuse_and_changed_image` | Enable `--cache-type radix`. |
| `test_overlapping_mixed_batch` | Set `--max-running-requests 3`. |
| `test_cancel_image_and_recover` | Use a context of at least 2,048 tokens. |
| `test_pause_restores_visual_request` | Use radix caching, a host cache and eight request slots. Size the pool so histories grow beyond the available GPU space. |
| `test_mtp_verifies_image_generation` | Use an MTP-capable checkpoint and `--speculative-method mtp`. |

For Qwen4 OCR, use a fresh NVFP4 or UD-Q4_K_XL server with `--cache-type naive`
and run `python -m pytest -q "$T/qwen4_cold_ocr_cases.py"`. Compare prefill
limits of 128 and 512 tokens. For GGUF, supply the matching vision projector.

## Compare with the model processor

Set `HF_SNAPSHOT` to the matching local Hugging Face checkpoint. For a copied
snapshot, supply its revision with `--revision`. Run the recorder separately from
the server if they cannot share GPU memory.

```bash
export BR_IMAGE_REFERENCE=/tmp/image-reference.json
python "$T/reference.py" "$HF_SNAPSHOT" "$BR_IMAGE_REFERENCE" --device cuda:0
python -m pytest -q "$T/reference_cases.py"
```

For Qwen4, pass `--template-kwargs '{"enable_thinking":false,"reasoning_effort":"off"}'`
to the recorder. For CPU-only prompt accounting, omit `--device` and run
`python -m pytest -q "$T/reference_cases.py::test_prompt_accounting"`.

## Other image paths

- [Projector startup](startup_cases.py) launches temporary servers. Set
  `BR_IMAGE_MODEL` to a working GGUF, `BR_IMAGE_INCOMPATIBLE_MMPROJ` to an
  incompatible projector and `BR_IMAGE_WRONG_TYPE` to a GGUF of the wrong type.
- [HTTPS delivery](https_cases.py) uses `BR_IMAGE_HTTPS_PORTRAIT`, a trusted
  HTTPS URL for the [portrait](portrait.jpg).
- [Image history](history_cases.py) checks whether the server retains earlier images.
- [Wide images](wide_encoder.py) compares encoder outputs with the Hugging Face model.

To check image order in parallel tool results, record the reference with the
matching processor, then run the HTTP cases.

```bash
export BR_IMAGE_TOOL_REFERENCE=/tmp/tool-image-reference.json
python "$T/tool_result_cases.py" "$HF_SNAPSHOT" "$BR_IMAGE_TOOL_REFERENCE"
python -m pytest -q "$T/tool_result_cases.py"
```
