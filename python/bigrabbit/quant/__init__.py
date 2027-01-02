"""Public precision choices that are independent of the model: dense projection weights
(``--dense-quant``). Models declare operators by role; the plan resolved here picks the
implementation and the weight encoding once, at startup or conversion."""

KV_OPTIONS = ("auto", "bf16", "int8", "int4")
