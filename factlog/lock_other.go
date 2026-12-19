//go:build !unix && !windows

package factlog

import (
	"errors"
	"os"
)

const usesExclusiveCreateFallback = true

func tryKernelLock(_ *os.File) (bool, error) {
	return false, nil
}

func unlockKernelLock(_ *os.File) error {
	return nil
}

func tryExclusiveCreateFallback(lockPath string) (*os.File, error) {
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err == nil {
		return f, nil
	}
	if errors.Is(err, os.ErrExist) || errors.Is(err, os.ErrPermission) {
		return nil, nil
	}
	return nil, err
}
