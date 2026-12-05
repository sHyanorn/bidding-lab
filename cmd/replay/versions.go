package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"

	ort "github.com/yalue/onnxruntime_go"
)

// The versions of PREREGISTRATION 13 and the library of D017 (D070).
const (
	goVersion        = "go1.27.4"
	ortModule        = "github.com/yalue/onnxruntime_go"
	ortModuleVersion = "v1.38.0"
	ortVersion       = "1.31.1"
	libraryBytes     = 29352200
	librarySHA256    = "fc44112fbe06d7d689c57e11d3862031f64711007e4ee020f8eed5185fd2c1d3"
)

// versions are recorded with every result.
type versions struct {
	Go            string `json:"go"`
	OnnxruntimeGo string `json:"onnxruntime_go"`
	Onnxruntime   string `json:"onnxruntime"`
	LibrarySHA256 string `json:"library_sha256"`
}

// checkVersions checks the Go release, the build, the library file and the library's own
// version, in that order, and leaves the library loaded. Every mode runs it before reading data.
// The library is hashed and loaded by one absolute path: dlopen searches the loader's path for a
// name without a slash, which would load a file other than the one hashed.
func checkVersions(library string) (versions, error) {
	library, err := filepath.Abs(library)
	if err != nil {
		return versions{}, err
	}
	if err := checkGo(runtime.Version()); err != nil {
		return versions{}, err
	}
	info, ok := debug.ReadBuildInfo()
	if err := checkBuild(info, ok); err != nil {
		return versions{}, err
	}
	if err := checkLibrary(library); err != nil {
		return versions{}, err
	}
	// A process loads one library; tests call this more than once with the same one.
	if !ort.IsInitialized() {
		ort.SetSharedLibraryPath(library)
		if err := ort.InitializeEnvironment(); err != nil {
			return versions{}, err
		}
	}
	if err := checkORT(ort.GetVersion()); err != nil {
		return versions{}, err
	}
	return versions{goVersion, ortModuleVersion, ortVersion, librarySHA256}, nil
}

func checkGo(v string) error {
	if v != goVersion {
		return fmt.Errorf("go: expected %s, found %s", goVersion, v)
	}
	return nil
}

// checkBuild requires onnxruntime_go at its version without a replacement, and GOAMD64=v1 so
// that the compiler emits no fused multiply-add (D051).
func checkBuild(info *debug.BuildInfo, ok bool) error {
	if !ok {
		return fmt.Errorf("build: no build information in the binary")
	}
	found := "not a dependency"
	for _, d := range info.Deps {
		if d.Path != ortModule {
			continue
		}
		found = d.Version
		if d.Replace != nil {
			found += " replaced by " + d.Replace.Path + " " + d.Replace.Version
		}
	}
	if found != ortModuleVersion {
		return fmt.Errorf("%s: expected %s, found %s", ortModule, ortModuleVersion, found)
	}
	amd64 := "not set"
	for _, s := range info.Settings {
		if s.Key == "GOAMD64" {
			amd64 = s.Value
		}
	}
	if amd64 != "v1" {
		return fmt.Errorf("GOAMD64: expected v1, found %s", amd64)
	}
	return nil
}

// checkLibrary checks the library file against the SHA-256 and size it has in the wheel.
func checkLibrary(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("library: %w", err)
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != librarySHA256 || len(data) != libraryBytes {
		return fmt.Errorf("library %s: expected SHA-256 %s and %d bytes, found %s and %d bytes",
			path, librarySHA256, libraryBytes, got, len(data))
	}
	return nil
}

func checkORT(v string) error {
	if v != ortVersion {
		return fmt.Errorf("onnxruntime: expected %s, found %s", ortVersion, v)
	}
	return nil
}
