"""Build one offline LLM from a JSON spec, run its greedy jobs, print one RESULT line.

spec: model, dtype, port, kwargs (LLM keyword arguments), jobs: [{prompts, max_tokens,
images?: [color or null per prompt]}]. On a failed construction the result carries the error
and how much GPU and host memory the attempt reached.
"""

import io
import json
import sys
import traceback


def status_bytes(field):
    for line in open("/proc/self/status"):
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    return 0


def png(color):
    from PIL import Image

    data = io.BytesIO()
    Image.new("RGB", (224, 224), color).save(data, format="PNG")
    return data.getvalue()


def gpu_peak(torch):
    return torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0


def main():
    spec = json.load(open(sys.argv[1]))
    import torch
    from bigrabbit.core import SamplingParams
    from bigrabbit.llm import LLM

    rss_before = status_bytes("VmRSS")
    try:
        llm = LLM(spec["model"], dtype=getattr(torch, spec["dtype"]), distributed_port=spec["port"],
                  **spec["kwargs"])
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}", "gpu_peak": gpu_peak(torch),
                "host_peak_delta": status_bytes("VmHWM") - rss_before}
    result = {"allocated": torch.cuda.memory_allocated(), "gpu_peak": gpu_peak(torch),
              "host_peak_delta": status_bytes("VmHWM") - rss_before, "jobs": []}
    try:
        for job in spec["jobs"]:
            params = SamplingParams(temperature=0.0, max_tokens=job["max_tokens"], ignore_eos=True)
            images = job.get("images")
            if images is not None:
                images = [[png(color)] if color else None for color in images]
            try:
                outputs = llm.generate(job["prompts"], params, images=images)
                result["jobs"].append([output["token_ids"] for output in outputs])
            except Exception:
                result["jobs"].append({"error": traceback.format_exc()})
    finally:
        llm.shutdown()
    return result


if __name__ == "__main__":
    print("RESULT " + json.dumps(main()), flush=True)
