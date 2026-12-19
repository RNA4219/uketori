package factlog

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// DefaultLockTimeout bounds cross-process writer lock acquisition when multiple CLI or service
// processes contend on the same store directory.
const DefaultLockTimeout = 15 * time.Second

// AcquireExclusiveLockFile acquires a portable, cross-process exclusive lockfile using atomic
// O_CREATE|O_EXCL file creation (CGO_ENABLED=0 compatible across Windows, Linux, and macOS).
// It retries with bounded backoff up to timeout before returning ErrWriterBusy.
func AcquireExclusiveLockFile(lockPath string, timeout time.Duration) (func(), error) {
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return nil, err
	}
	deadline := time.Now().Add(timeout)
	wait := 4 * time.Millisecond
	const maxWait = 40 * time.Millisecond

	for {
		f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			_, _ = fmt.Fprintf(f, "pid=%d acquired_unix_nano=%d\n", os.Getpid(), time.Now().UnixNano())
			released := false
			release := func() {
				if released {
					return
				}
				released = true
				_ = f.Close()
				_ = os.Remove(lockPath)
			}
			return release, nil
		}
		if !errors.Is(err, os.ErrExist) && !errors.Is(err, os.ErrPermission) {
			return nil, err
		}
		if timeout <= 0 || !time.Now().Before(deadline) {
			return nil, fmt.Errorf("%w: lockfile %s held by another process", ErrWriterBusy, filepath.Base(lockPath))
		}
		// Add deterministic per-PID sub-millisecond jitter to avoid lock-step thundering herds.
		jitter := time.Duration(os.Getpid()%7) * 500 * time.Microsecond
		sleepDur := wait + jitter
		if rem := time.Until(deadline); sleepDur > rem && rem > 0 {
			sleepDur = rem
		}
		time.Sleep(sleepDur)
		if wait < maxWait {
			wait = min(maxWait, wait*2)
		}
	}
}
