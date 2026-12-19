//go:build windows

package factlog

import (
	"errors"
	"os"
	"syscall"
	"unsafe"
)

const usesExclusiveCreateFallback = false

const (
	lockfileFailImmediately = 0x00000001
	lockfileExclusiveLock   = 0x00000002
	// Lock a 1-byte sentinel at virtual offset 1 GiB so diagnostic metadata reads/writes at offset 0
	// never collide with Windows mandatory byte-range locking.
	windowsKernelLockOffset = uint32(1 << 30)

	errSharingViolation = syscall.Errno(32) // ERROR_SHARING_VIOLATION
	errLockViolation    = syscall.Errno(33) // ERROR_LOCK_VIOLATION
)

var (
	modkernel32      = syscall.NewLazyDLL("kernel32.dll")
	procLockFileEx   = modkernel32.NewProc("LockFileEx")
	procUnlockFileEx = modkernel32.NewProc("UnlockFileEx")
)

func tryKernelLock(f *os.File) (bool, error) {
	ol := &syscall.Overlapped{Offset: windowsKernelLockOffset}
	r1, _, e1 := syscall.SyscallN(
		procLockFileEx.Addr(),
		f.Fd(),
		uintptr(lockfileExclusiveLock|lockfileFailImmediately),
		0,
		1,
		0,
		uintptr(unsafe.Pointer(ol)),
	)
	if r1 != 0 {
		return true, nil
	}
	if errors.Is(e1, errLockViolation) || errors.Is(e1, errSharingViolation) {
		return false, nil
	}
	if e1 != 0 {
		return false, e1
	}
	return false, syscall.EINVAL
}

func unlockKernelLock(f *os.File) error {
	ol := &syscall.Overlapped{Offset: windowsKernelLockOffset}
	r1, _, e1 := syscall.SyscallN(
		procUnlockFileEx.Addr(),
		f.Fd(),
		0,
		1,
		0,
		uintptr(unsafe.Pointer(ol)),
	)
	if r1 != 0 {
		return nil
	}
	if e1 != 0 {
		return e1
	}
	return syscall.EINVAL
}

func tryExclusiveCreateFallback(_ string) (*os.File, error) {
	return nil, nil
}
