

HF arithmetic is opt-in (`MOE_HF_FFN=0` by default). The reduction table is calibrated to sm80, Torch 2.6, hidden=3072 and intermediate=1024. It is not portable cuBLAS algorithm selection. Routed inputs must have one globally contiguous span per expert, guaranteed by dispatch regrouping; the span length selects the reduction, not tile height. Shared GateUp uses HF arithmetic only at T1024, while shared Down uses its HF path at supported shorter lengths too. Other shapes/dtypes keep generic arithmetic. Rerun the original every-element gate when changing hardware or reference stack.
