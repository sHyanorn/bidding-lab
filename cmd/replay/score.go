package main

import (
	"fmt"
	"regexp"

	ort "github.com/yalue/onnxruntime_go"

	"github.com/sHyanorn/bidding-lab/pacing"
)

// batch is the batch of the scores of record (D055).
const batch = 16384

var outputName = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)

// graphOutputs checks that the graph takes x, int64 [n, 11], and returns float32 [n] outputs,
// and returns their names in the graph's order.
func graphOutputs(graph []byte) ([]string, error) {
	inputs, outputs, err := ort.GetInputOutputInfoWithONNXData(graph)
	if err != nil {
		return nil, err
	}
	if len(inputs) != 1 || inputs[0].Name != "x" || inputs[0].DataType != ort.TensorElementDataTypeInt64 ||
		len(inputs[0].Dimensions) != 2 || inputs[0].Dimensions[1] != pacing.Fields {
		return nil, fmt.Errorf("inputs %v, expected one, x int64 [n, %d]", inputs, pacing.Fields)
	}
	names := make([]string, len(outputs))
	for i, o := range outputs {
		if o.DataType != ort.TensorElementDataTypeFloat || len(o.Dimensions) != 1 || !outputName.MatchString(o.Name) {
			return nil, fmt.Errorf("output %v, expected float32 [n] with a lower-case name", o.String())
		}
		names[i] = o.Name
	}
	if len(names) == 0 {
		return nil, fmt.Errorf("no outputs")
	}
	return names, nil
}

// destroy releases d and keeps its error if no earlier one was returned.
func destroy(err *error, d interface{ Destroy() error }) {
	if e := d.Destroy(); e != nil && *err == nil {
		*err = e
	}
}

// score runs the graph, given as the bytes whose SHA-256 was checked, over x, int64 [n, 11] row-major, with the session of D055: CPU only, one
// intra-op and one inter-op thread, sequential execution, every graph optimisation, batches of
// 16,384 rows from the first with the last partial batch kept. It returns each output's float32
// values in row order.
func score(graph []byte, names []string, x []int64) (out [][]float32, err error) {
	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, err
	}
	defer destroy(&err, opts)
	for _, set := range []error{
		opts.SetIntraOpNumThreads(1),
		opts.SetInterOpNumThreads(1),
		opts.SetExecutionMode(ort.ExecutionModeSequential),
		opts.SetGraphOptimizationLevel(ort.GraphOptimizationLevelEnableAll),
	} {
		if set != nil {
			return nil, set
		}
	}
	session, err := ort.NewDynamicAdvancedSessionWithONNXData(graph, []string{"x"}, names, opts)
	if err != nil {
		return nil, err
	}
	defer destroy(&err, session)

	n := len(x) / pacing.Fields
	out = make([][]float32, len(names))
	for j := range out {
		out[j] = make([]float32, 0, n)
	}
	for start := 0; start < n; start += batch {
		rows := min(batch, n-start)
		if err := scoreBatch(session, x[start*pacing.Fields:(start+rows)*pacing.Fields], rows, out); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func scoreBatch(session *ort.DynamicAdvancedSession, x []int64, rows int, out [][]float32) (err error) {
	input, err := ort.NewTensor(ort.NewShape(int64(rows), pacing.Fields), x)
	if err != nil {
		return err
	}
	defer destroy(&err, input)
	values := make([]ort.Value, len(out))
	if err := session.Run([]ort.Value{input}, values); err != nil {
		return err
	}
	for _, v := range values {
		defer destroy(&err, v)
	}
	for j, v := range values {
		t, ok := v.(*ort.Tensor[float32])
		if !ok || !t.GetShape().Equals(ort.NewShape(int64(rows))) {
			return fmt.Errorf("output %d: %T of shape %v, expected float32 [%d]", j, v, v.GetShape(), rows)
		}
		out[j] = append(out[j], t.GetData()...)
	}
	return nil
}
