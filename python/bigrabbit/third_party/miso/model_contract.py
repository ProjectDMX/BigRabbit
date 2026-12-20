"""Checkpoint identity required by a frozen probe bank, not a model-support claim."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ModelContract:
    model: str
    revision: str
    hidden_size: int
    num_hidden_layers: int
    end_token_ids: tuple[int, ...]
    model_type: str = "llama"  # HF config model_type the bank's capture path was validated on

    def validate(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty checkpoint identifier")
        if not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("revision must pin a full checkpoint commit")
        for name in ("hidden_size", "num_hidden_layers"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        ids = self.end_token_ids
        if (not isinstance(ids, tuple) or not ids or
                any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError("end_token_ids must contain unique nonnegative integers")
        if not isinstance(self.model_type, str) or not self.model_type.strip():
            raise ValueError("model_type must be a nonempty HF model type")

    def matches(self, other):
        return (isinstance(other, ModelContract) and
                (self.model, self.revision, self.hidden_size, self.num_hidden_layers,
                 frozenset(self.end_token_ids), self.model_type) ==
                (other.model, other.revision, other.hidden_size, other.num_hidden_layers,
                 frozenset(other.end_token_ids), other.model_type))

    def validate_runtime(self, config):
        """Check the resolved engine config, including generation-config EOS overrides."""
        hf = config.hf_config
        ids = config.try_get_generation_config().get("eos_token_id", hf.eos_token_id)
        if type(ids) is int:
            ids = [ids]
        if (not isinstance(ids, (list, tuple)) or
                any(type(i) is not int for i in ids) or
                set(ids) != set(self.end_token_ids) or
                hf._commit_hash != self.revision or
                hf.hidden_size != self.hidden_size or
                hf.num_hidden_layers != self.num_hidden_layers or
                hf.model_type != self.model_type):
            raise ValueError("resolved model does not match the configured monitor-bank contract")


LLAMA31_8B = ModelContract("meta-llama/Llama-3.1-8B-Instruct",
    "0e9e39f249a16976918f6564b8830bc894c89659", 4096, 32, (128001, 128008, 128009))
# The ACIArena guard probes were trained on this checkpoint.
QWEN3_8B = ModelContract("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218",
    4096, 36, (151645, 151643), "qwen3")

# BigRabbit checkpoints (local directories, loaded by BigRabbit, not vLLM).
# ``model`` is the checkpoint's identity, not a path: a BigRabbit deployment
# names its local directory in ``model`` and this identity in ``model_id``.
# Qwen3.5-4B pins its hub commit (recorded in the download metadata of the
# local copy); the Qwen3.8-Flash-Next NoWAG checkpoint has no hub commit, so
# its revision pins sha1(config.json) of the local directory instead.
# validate_checkpoint() checks either form against the directory at startup.
QWEN35_4B = ModelContract("Qwen/Qwen3.5-4B",
    "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 2560, 32, (248046, 248044), "qwen3_5")
# The bigrabbit_guard probe was trained on this checkpoint (layer 31, mixed read).
QWEN38_FLASH_NEXT = ModelContract("Qwen3.8-Flash-Next-NoWAG",
    "7672e4eca2b6bfe42180fc698fc55a78307424dd", 2560, 48, (248046, 248044), "qwen4_exp")
BIGRABBIT_CONTRACTS = (QWEN35_4B, QWEN38_FLASH_NEXT)


def bigrabbit_contract(model_id=None, path=None):
    """The known BigRabbit contract named by ``model_id``, else the one whose
    pinned revision matches the local checkpoint directory ``path``."""
    if model_id is not None:
        return next((c for c in BIGRABBIT_CONTRACTS if c.model == model_id), None)
    if path is None:
        return None
    from pathlib import Path
    try:
        if not (Path(path) / "config.json").is_file():
            return None
        revision = checkpoint_revision(path)
    except OSError:
        return None
    return next((c for c in BIGRABBIT_CONTRACTS if c.revision == revision), None)


def checkpoint_revision(path):
    """The pinned identity of a local checkpoint directory: its hub commit when
    the download metadata records one, else sha1(config.json)."""
    import hashlib
    from pathlib import Path
    root = Path(path)
    meta = root / ".cache" / "huggingface" / "download" / "config.json.metadata"
    if meta.is_file():
        commit = meta.read_text().split("\n", 1)[0].strip()
        if re.fullmatch(r"[0-9a-f]{40}", commit):
            return commit
    return hashlib.sha1((root / "config.json").read_bytes()).hexdigest()


def validate_checkpoint(contract, path=None):
    """Check a local checkpoint directory against ``contract`` (text config
    width/depth, model type, EOS ids from generation_config/tokenizer, revision)."""
    import json
    from pathlib import Path
    root = Path(path or contract.model)
    config = json.loads((root / "config.json").read_text())
    text = config.get("text_config", config)
    eos = set()
    for source in (root / "generation_config.json", ):
        if source.is_file():
            ids = json.loads(source.read_text()).get("eos_token_id")
            eos.update([ids] if type(ids) is int else (ids or ()))
    tokenizer = root / "tokenizer.json"
    if tokenizer.is_file():
        added = {t["content"]: t["id"] for t in json.loads(tokenizer.read_text()).get("added_tokens", ())}
        eos.update(added[t] for t in ("<|im_end|>", "<|endoftext|>") if t in added)
    problems = []
    if text.get("hidden_size") != contract.hidden_size:
        problems.append(f"hidden_size {text.get('hidden_size')} != {contract.hidden_size}")
    if text.get("num_hidden_layers") != contract.num_hidden_layers:
        problems.append(f"num_hidden_layers {text.get('num_hidden_layers')} != {contract.num_hidden_layers}")
    if config.get("model_type") != contract.model_type:
        problems.append(f"model_type {config.get('model_type')!r} != {contract.model_type!r}")
    if not set(contract.end_token_ids) <= eos:
        problems.append(f"end tokens {sorted(contract.end_token_ids)} not in checkpoint EOS {sorted(eos)}")
    revision = checkpoint_revision(root)
    if revision != contract.revision:
        problems.append(f"revision {revision} != {contract.revision}")
    if problems:
        raise ValueError(f"checkpoint {root} does not match its model contract: " + "; ".join(problems))
    return revision
