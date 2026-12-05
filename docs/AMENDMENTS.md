# Amendments

Changes after the registration (PREREGISTRATION 15): what changed, why, and whether the change was made after R4. A rerun of an interrupted read is recorded here too (PREREGISTRATION 12).

## A001 `conversion` sets the delay of the λ fit
- Date: 2026-12-05, before R3 and R4
- Change: none to any computation. PREREGISTRATION 2 lists the column as "`conversion` (counts only)", while METHODS 5.1 and S5b (PREREGISTRATION 11) also use it to set the delay of the λ fit: `x = conversion_timestamp - timestamp` on rows with `conversion = 1` and -1 on the others, the notebook's `gap_click_sale` (cell 7). The code follows METHODS 5.1
- Why: the column list and the definitions disagree; this entry records which one the code follows
- After R4: no

## A002 The exported graphs hold no shape entries for their weights
- Date: 2026-12-05, before any M4 step reads validation rows
- Change: none to any registered computation or setting. `models.export_onnx` removes from each exported graph the `value_info` entries that name an initializer, which torch 2.15.0's exporter writes for every weight and constant. `quantize_dynamic` (METHODS 11; D055) first rewrites each Gemm whose weight enters transposed (`transB = 1`, every Linear layer of the towers) as a MatMul by replacing the weight with its transpose under the same name, without changing its entry, then runs ONNX shape inference, which stops on the stale shape: on the synthetic DeepFM and ESMM of the tests, `InferenceError: [ShapeInferenceError] Inferred shape and existing shape differ in dimension 0: (44) vs (16)`. LR's graph has no Gemm and its call ran without the change. An initializer holds its own shape, so the graph computes the same: on 32,768 synthetic rows the float32 scores of the synthetic DeepFM, ESMM and LR are equal bit for bit with and without the entries, and the graphs without them pass `onnx.checker` with the full check and strict shape inference. The call, its arguments and the absence of a pre-processing step stay as D055 fixes them
- Why: D055 stops M4 when the registered int8 call raises for a network, until a fix lets the call run as registered, by amendment (PREREGISTRATION 4 and 15)
- After R4: yes; it lets a registered step run as registered (PREREGISTRATION 4)
