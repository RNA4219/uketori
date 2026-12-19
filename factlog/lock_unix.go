//go:build unix

package factlog

import (
	"errors"
	"os"
	"syscall"
)

const usesExclusiveCreateFallback = false

func tryKernelLock(f *os.File) (bool, error) {
	err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
	if err == nil {
		return true, nil
	}
	if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) || errors.Is(err, syscall.EINTR) {
		return false, nil
	}
	return false, err
}

func unlockKernelLock(f *os.File) error {
	return syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
}

func tryExclusiveCreateFallback(_ string) (*os.File, error) {
	return nil, nil
}
