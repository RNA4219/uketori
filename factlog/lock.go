package factlog

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"
)

// DefaultLockTimeout bounds cross-process writer lock acquisition when multiple CLI or service
// processes contend on the same store directory.
const DefaultLockTimeout = 15 * time.Second

// AcquireExclusiveLockFile acquires an OS-kernel-managed cross-process exclusive writer lock
// (flock(2) on Linux/macOS/Unix, LockFileEx on Windows; CGO_ENABLED=0, zero external dependencies).
//
// Design invariants:
//  1. Automatic Crash Release: Because lock ownership lives in the OS kernel open-file-description /
//     HANDLE table rather than mere lockfile existence (O_CREATE|O_EXCL), an abrupt process crash
//     (SIGKILL, TerminateProcess, power loss) releases the lock immediately upon kernel handle teardown
//     with zero stale-lockfile deadlock.
//  2. Inode / File-Identity Verification: Lockfiles are never unlinked on normal release, and after
//     acquiring the non-blocking kernel lock we verify os.SameFile(f.Stat(), os.Stat(lockPath)) so an
//     external unlink/recreate race can never split lock ownership across two inodes.
//  3. Bounded Contention Backoff: Retries non-blocking kernel lock acquisition with deterministic
//     jittered backoff up to timeout before returning ErrWriterBusy.
func AcquireExclusiveLockFile(lockPath string, timeout time.Duration) (func(), error) {
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return nil, err
	}
	deadline := time.Now().Add(timeout)
	wait := 4 * time.Millisecond
	const maxWait = 40 * time.Millisecond

	for {
		f, err := openAndTryLock(lockPath)
		if err != nil {
			return nil, err
		}
		if f != nil {
			writeLockDiagnostics(f)
			released := false
			release := func() {
				if released {
					return
				}
				released = true
				_ = unlockAndClose(f, lockPath)
				runtime.KeepAlive(f)
			}
			return release, nil
		}

		if timeout <= 0 || !time.Now().Before(deadline) {
			return nil, fmt.Errorf("%w: lockfile %s held by another active process", ErrWriterBusy, filepath.Base(lockPath))
		}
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

func openAndTryLock(lockPath string) (*os.File, error) {
	if usesExclusiveCreateFallback {
		return tryExclusiveCreateFallback(lockPath)
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	acquired, lockErr := tryKernelLock(f)
	if lockErr != nil {
		_ = f.Close()
		return nil, lockErr
	}
	if !acquired {
		_ = f.Close()
		return nil, nil
	}

	// Verify the locked file descriptor still matches the current directory entry at lockPath
	// (defends against external rm + recreate TOCTOU between OpenFile and tryKernelLock).
	fdInfo, fdErr := f.Stat()
	pathInfo, pathErr := os.Stat(lockPath)
	if fdErr != nil || pathErr != nil || !os.SameFile(fdInfo, pathInfo) {
		_ = unlockKernelLock(f)
		_ = f.Close()
		return nil, nil
	}
	return f, nil
}

func writeLockDiagnostics(f *os.File) {
	// Best-effort diagnostic metadata at byte offset 0 (disjoint from Windows high-offset lock byte).
	_ = f.Truncate(0)
	_, _ = f.Seek(0, 0)
	_, _ = fmt.Fprintf(f, "pid=%d acquired_unix_nano=%d\n", os.Getpid(), time.Now().UnixNano())
}

func unlockAndClose(f *os.File, lockPath string) error {
	if usesExclusiveCreateFallback {
		err := f.Close()
		_ = os.Remove(lockPath)
		return err
	}
	uErr := unlockKernelLock(f)
	cErr := f.Close()
	if uErr != nil {
		return uErr
	}
	return cErr
}
