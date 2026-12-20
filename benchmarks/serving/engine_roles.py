"""Check offline generation across batches on a single LLM instance."""

import argparse
import json

from bigrabbit.concurrency import TARGETS
from bigrabbit.core import SamplingParams
from bigrabbit.llm import LLM
from bigrabbit.scheduler.llm.control_port import Decision


class PauseProbe:
    name = "pause_probe"
    phase = "reference"

    @classmethod
    def from_config(cls, config, runtime):
        return probe

    def on_step(self, step):
        if self.phase == "fill" and step.k == 2:
            self.phase = "pair"

    def decide(self, queue, ledger):
        if self.phase == "reference":
            return Decision()
        running = [uid for uid, _ in queue.running]
        if self.phase == "fill":
            return Decision(admit_new=2 - len(running))
        if self.phase == "pair":
            self.uid = running[0]
            self.phase = "pausing"
            return Decision(admit_new=0, pause=[self.uid], resume=[])

        ready = [uid for uid, _, on_host in queue.paused if on_host]
        if self.phase == "pausing":
            if self.uid in ready:
                self.phase = "held"
            return Decision(admit_new=0, resume=[])
        if self.phase == "held":
            assert self.uid in ready, "Restored despite an empty resume list"
            self.phase = "resuming"
        if self.phase == "resuming":
            if self.uid not in running:
                return Decision(admit_new=0, resume=[self.uid])
            assert queue.waiting_new, "Started another prompt with admission closed"
            self.phase = "failed"
            raise RuntimeError("Deliberate strategy failure with pending work")
        self.phase = "called after failure"
        return Decision()

    def report(self):
        return {"phase": self.phase}


probe = PauseProbe()


def check_batches(llm, rows, use_probe):
    prompts = [f"{i + 1}, " * (12 + i % 5) for i in range(rows + 1)]
    lengths = [16, 24] + [1 + i % 5 for i in range(rows - 1)]
    params = [SamplingParams(temperature=0, ignore_eos=True, max_tokens=n) for n in lengths]

    def generate(start, stop):
        results = llm.generate(prompts[start:stop], params[start:stop])
        ids = [result["token_ids"] for result in results]
        assert list(map(len, ids)) == lengths[start:stop], ids
        return ids

    reference = generate(0, 1) + generate(1, rows + 1)
    try:
        llm.generate([[1], [-1]], params[:2])
    except ValueError as error:
        assert "request 1" in str(error), error
    else:
        raise AssertionError("Invalid token ID in the second request was accepted")

    if use_probe:
        probe.phase = "fill"
    mixed = generate(0, rows + 1)
    for i, (actual, expected) in enumerate(zip(mixed, reference)):
        assert actual == expected, (i, actual, expected)
    assert generate(0, 1) == reference[:1]
    if use_probe:
        assert probe.phase == "failed", probe.phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--probe", action="store_true", help="Pause, restore and fail with work queued. Needs host cache.")
    parser.add_argument("--options", type=json.loads, default={}, help="Extra LLM keyword arguments as JSON")
    args = parser.parse_args()
    if args.rows < 2:
        parser.error("The mixed batch needs at least two rows")
    if args.probe:
        TARGETS[probe.name] = PauseProbe
    llm = LLM(
        args.model,
        max_running_req=args.rows,
        speculative_num_steps=0,
        concurrency_control=probe.name if args.probe else "off",
        prefill_ahead="off",
        **args.options,
    )
    try:
        check_batches(llm, args.rows, args.probe)
        mode = "pause, restore and strategy error recovery" if args.probe else "control off"
        print(f"PASS offline batches ({args.rows} rows, {mode})")
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
