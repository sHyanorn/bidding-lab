package pacing

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// TableFormat is the format string of every table header (D057).
const TableFormat = "bidding-lab table 1"

const headerFile = "header.json"

var itemSize = map[string]int64{"int8": 1, "uint8": 1, "int64": 8, "float32": 4, "float64": 8}

// Column describes one raw little-endian, row-major file of a table.
type Column struct {
	Name   string  `json:"name"`
	Dtype  string  `json:"dtype"`
	Shape  []int64 `json:"shape"`
	File   string  `json:"file"`
	Bytes  int64   `json:"bytes"`
	SHA256 string  `json:"sha256"`
}

// Header is a table's header.json.
type Header struct {
	Format  string         `json:"format"`
	Kind    string         `json:"kind"`
	Columns []Column       `json:"columns"`
	Meta    map[string]any `json:"meta"`
}

// Table is a table whose header and every column file have been checked.
type Table struct {
	Dir    string
	Header Header
	SHA256 string // of header.json: the table's name in records
}

// ReadTable reads the table in dir and refuses it unless it is of kind and every column's dtype,
// shape, bytes and SHA-256 hold (D057). Callers check the column names, order and shapes of
// their kind with Expect.
func ReadTable(dir, kind string) (*Table, error) {
	raw, err := os.ReadFile(filepath.Join(dir, headerFile))
	if err != nil {
		return nil, err
	}
	var h Header
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&h); err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	if h.Format != TableFormat || h.Kind != kind {
		return nil, fmt.Errorf("%s: format %q kind %q, expected %q kind %q", dir, h.Format, h.Kind, TableFormat, kind)
	}
	sum := sha256.Sum256(raw)
	t := &Table{Dir: dir, Header: h, SHA256: hex.EncodeToString(sum[:])}
	seen := map[string]bool{}
	for _, c := range h.Columns {
		if seen[c.Name] {
			return nil, fmt.Errorf("%s: column %q twice", dir, c.Name)
		}
		seen[c.Name] = true
		if _, err := t.load(c); err != nil {
			return nil, err
		}
	}
	return t, nil
}

// load reads a column's file and checks its dtype, bytes, size and SHA-256.
func (t *Table) load(c Column) ([]byte, error) {
	size, ok := itemSize[c.Dtype]
	if !ok {
		return nil, fmt.Errorf("%s: column %q dtype %q, expected one of int8, uint8, int64, float32, float64", t.Dir, c.Name, c.Dtype)
	}
	if len(c.Shape) == 0 {
		return nil, fmt.Errorf("%s: column %q has no shape", t.Dir, c.Name)
	}
	for _, d := range c.Shape {
		if d < 0 {
			return nil, fmt.Errorf("%s: column %q shape %v", t.Dir, c.Name, c.Shape)
		}
		size *= d
	}
	if c.Bytes != size {
		return nil, fmt.Errorf("%s: column %q bytes %d, expected %d for shape %v", t.Dir, c.Name, c.Bytes, size, c.Shape)
	}
	if c.File == "" || c.File != filepath.Base(c.File) || c.File == headerFile || strings.HasPrefix(c.File, ".") {
		return nil, fmt.Errorf("%s: column %q file %q, expected a plain file name", t.Dir, c.Name, c.File)
	}
	data, err := os.ReadFile(filepath.Join(t.Dir, c.File))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) != c.Bytes {
		return nil, fmt.Errorf("%s: %s holds %d bytes, expected %d", t.Dir, c.File, len(data), c.Bytes)
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != c.SHA256 {
		return nil, fmt.Errorf("%s: %s SHA-256 %s, expected %s", t.Dir, c.File, got, c.SHA256)
	}
	return data, nil
}

// Expect refuses the table unless its columns are exactly specs, in order. A spec is
// "name dtype dims", dims comma-separated: a number, or a letter that must take the same value
// in every column. It returns the letters' values.
func (t *Table) Expect(specs ...string) (map[string]int64, error) {
	cols := t.Header.Columns
	if len(cols) != len(specs) {
		return nil, fmt.Errorf("%s: %d columns, expected %d (%s)", t.Dir, len(cols), len(specs), strings.Join(specs, "; "))
	}
	dims := map[string]int64{}
	for i, spec := range specs {
		f := strings.Fields(spec)
		c := cols[i]
		symbols := strings.Split(f[2], ",")
		bad := c.Name != f[0] || c.Dtype != f[1] || len(c.Shape) != len(symbols)
		for j := 0; !bad && j < len(symbols); j++ {
			want, err := strconv.ParseInt(symbols[j], 10, 64)
			if err != nil {
				v, ok := dims[symbols[j]]
				if !ok {
					dims[symbols[j]] = c.Shape[j]
					continue
				}
				want = v
			}
			bad = c.Shape[j] != want
		}
		if bad {
			return nil, fmt.Errorf("%s: column %d is %s %s %v, expected %s", t.Dir, i, c.Name, c.Dtype, c.Shape, spec)
		}
	}
	return dims, nil
}

func (t *Table) column(name, dtype string) ([]byte, error) {
	for _, c := range t.Header.Columns {
		if c.Name == name {
			if c.Dtype != dtype {
				return nil, fmt.Errorf("%s: column %q is %s, expected %s", t.Dir, name, c.Dtype, dtype)
			}
			return t.load(c)
		}
	}
	return nil, fmt.Errorf("%s: no column %q", t.Dir, name)
}

// Values reads the column name of dtype T, checking its file again.
func Values[T int8 | uint8 | int64 | float32 | float64](t *Table, name string) ([]T, error) {
	var zero T
	var dtype string
	switch any(zero).(type) {
	case int8:
		dtype = "int8"
	case uint8:
		dtype = "uint8"
	case int64:
		dtype = "int64"
	case float32:
		dtype = "float32"
	case float64:
		dtype = "float64"
	}
	raw, err := t.column(name, dtype)
	if err != nil {
		return nil, err
	}
	out := make([]T, int64(len(raw))/itemSize[dtype])
	if _, err := binary.Decode(raw, binary.LittleEndian, out); err != nil {
		return nil, fmt.Errorf("%s: column %q: %w", t.Dir, name, err)
	}
	return out, nil
}

// OutColumn is a column to write: its values, a slice of int8, uint8, int64, float32 or float64,
// and its shape.
type OutColumn struct {
	Name  string
	Shape []int64
	Data  any
}

// WriteTable writes a new table into dir, which must not exist, and returns the SHA-256 of its
// header.json. As the Python writer does, it writes into dir.part, removing what an interrupted
// run left there, and renames it to dir when complete.
func WriteTable(dir, kind string, cols []OutColumn, meta map[string]any) (string, error) {
	if _, err := os.Stat(dir); err == nil {
		return "", fmt.Errorf("%s: already exists", dir)
	} else if !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}
	part := dir + ".part"
	if err := os.RemoveAll(part); err != nil {
		return "", err
	}
	if err := os.Mkdir(part, 0o755); err != nil {
		return "", err
	}
	h := Header{Format: TableFormat, Kind: kind, Meta: meta}
	for _, c := range cols {
		var dtype string
		switch c.Data.(type) {
		case []int8:
			dtype = "int8"
		case []uint8:
			dtype = "uint8"
		case []int64:
			dtype = "int64"
		case []float32:
			dtype = "float32"
		case []float64:
			dtype = "float64"
		default:
			return "", fmt.Errorf("column %q: values of type %T", c.Name, c.Data)
		}
		raw, err := binary.Append(nil, binary.LittleEndian, c.Data)
		if err != nil {
			return "", err
		}
		want := itemSize[dtype]
		for _, d := range c.Shape {
			want *= d
		}
		if int64(len(raw)) != want {
			return "", fmt.Errorf("column %q: %d bytes for shape %v of %s", c.Name, len(raw), c.Shape, dtype)
		}
		file := c.Name + ".bin"
		if err := os.WriteFile(filepath.Join(part, file), raw, 0o644); err != nil {
			return "", err
		}
		sum := sha256.Sum256(raw)
		h.Columns = append(h.Columns, Column{c.Name, dtype, c.Shape, file, want, hex.EncodeToString(sum[:])})
	}
	raw, err := json.MarshalIndent(h, "", "  ")
	if err != nil {
		return "", err
	}
	raw = append(raw, '\n')
	if err := os.WriteFile(filepath.Join(part, headerFile), raw, 0o644); err != nil {
		return "", err
	}
	if err := os.Rename(part, dir); err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}
