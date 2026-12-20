# GDN ReplaySSM

ReplaySSM represents a request's GatedDeltaNet state with a checkpoint and update records, avoiding a full state copy for every speculative verification position.

The engine enables it automatically when speculative decoding is active and the model's linear-attention component supports it. This uses the resolved draft step count, including the existing MTP default of two steps. `--speculative-num-steps 0` or `--speculative-method none` does not automatically enable ReplaySSM. `--enable-gdn-replayssm` still explicitly enables it for supported ordinary decoding.

The recurrent kernel stores update vectors, normalized keys and decay records
in FP32. Replay reconstructs the state with 3×TF32 matrix products. Rounding
can differ from ordinary decoding because the sums run in a different order.

For Qwen3.8 Flash-Next on one GPU with a 32-record ring, the update vectors
and keys occupy 36 MiB per request. Checkpoints, decay records and convolution
state require additional space. The runtime maps storage as requests need it.
