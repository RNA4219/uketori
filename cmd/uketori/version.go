package main

import (
	"flag"
	"io"
	"runtime"
	"runtime/debug"
)

// Build-time metadata overridable via:
//
//	go build -ldflags "-X main.Version=v0.2.2 -X main.Commit=<sha> -X main.BuildDate=<rfc3339>" ./cmd/uketori
var (
	Version   = "v0.2.2"
	Commit    = ""
	BuildDate = ""
)

type versionInfo struct {
	Name        string `json:"name"`
	Version     string `json:"version"`
	Commit      string `json:"commit"`
	BuildDate   string `json:"build_date,omitempty"`
	VCSModified bool   `json:"vcs_modified"`
	GoVersion   string `json:"go_version"`
	OS          string `json:"os"`
	Arch        string `json:"arch"`
	CGOEnabled  bool   `json:"cgo_enabled"`
}

func resolveVersionInfo() versionInfo {
	ver := Version
	if ver == "" {
		ver = "dev"
	}
	commit := Commit
	buildDate := BuildDate
	vcsModified := false
	cgoEnabled := false

	if bi, ok := debug.ReadBuildInfo(); ok && bi != nil {
		if (ver == "dev" || ver == "") && bi.Main.Version != "" && bi.Main.Version != "(devel)" {
			ver = bi.Main.Version
		}
		for _, s := range bi.Settings {
			switch s.Key {
			case "vcs.revision":
				if commit == "" {
					commit = s.Value
				}
			case "vcs.time":
				if buildDate == "" {
					buildDate = s.Value
				}
			case "vcs.modified":
				vcsModified = s.Value == "true"
			case "CGO_ENABLED":
				cgoEnabled = s.Value == "1"
			}
		}
	}
	if commit == "" {
		commit = "unknown"
	}

	return versionInfo{
		Name:        "uketori",
		Version:     ver,
		Commit:      commit,
		BuildDate:   buildDate,
		VCSModified: vcsModified,
		GoVersion:   runtime.Version(),
		OS:          runtime.GOOS,
		Arch:        runtime.GOARCH,
		CGOEnabled:  cgoEnabled,
	}
}

func cmdVersion(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("version", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	return writeJSON(stdout, resolveVersionInfo())
}
