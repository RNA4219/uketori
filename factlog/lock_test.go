package factlog

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestLockHelperProcess(t *testing.T) {
	if os.Getenv("UKETORI_LOCK_HELPER") != "1" {
		return
	}
	storeDir := os.Getenv("UKETORI_LOCK_HELPER_DIR")
	if storeDir == "" {
		os.Exit(2)
	}
	lg, err := Open(storeDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "helper open error: %v\n", err)
		os.Exit(3)
	}
	// Write one WAL transaction while holding the kernel lock, signal parent, then block until killed.
	if _, err := lg.Ingest(IngestRequest{
		Events: []FactEvent{{
			FactID: "f-kill", Op: OpAssert, Entity: "node", Attribute: "state",
			Value: "locked_by_child", Scope: "prod", ValidFrom: 0, ValidTo: 100,
		}},
	}); err != nil {
		fmt.Fprintf(os.Stderr, "helper ingest error: %v\n", err)
		os.Exit(4)
	}
	fmt.Println("LOCKED")
	_ = os.Stdout.Sync()
	for {
		time.Sleep(10 * time.Second)
	}
}

func TestKernelLockAutoReleasesOnAbruptProcessKill(t *testing.T) {
	dir := t.TempDir()
	lockPath := filepath.Join(dir, "wal.write.lock")

	// 1. Pre-populate a stale lockfile with a dead PID to verify pre-existing lockfiles never block acquisition.
	if err := os.WriteFile(lockPath, []byte("pid=99999999 acquired_unix_nano=1\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	// 2. Spawn a real child OS process that acquires the exclusive WAL lock and blocks forever.
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	cmd := exec.Command(exe, "-test.run=^TestLockHelperProcess$")
	cmd.Env = append(os.Environ(),
		"UKETORI_LOCK_HELPER=1",
		"UKETORI_LOCK_HELPER_DIR="+dir,
	)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	var stderr strings.Builder
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		t.Fatalf("start lock helper subprocess: %v", err)
	}
	defer func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
		}
	}()

	rd := bufio.NewReader(stdout)
	line, err := rd.ReadString('\n')
	if err != nil || strings.TrimSpace(line) != "LOCKED" {
		t.Fatalf("child helper failed to signal LOCKED (line=%q err=%v stderr=%s)", line, err, stderr.String())
	}

	// 3. While the child process is alive, a contending lock attempt MUST fail closed with ErrWriterBusy.
	if rel, err := AcquireExclusiveLockFile(lockPath, 60*time.Millisecond); !errors.Is(err, ErrWriterBusy) {
		if rel != nil {
			rel()
		}
		t.Fatalf("expected ErrWriterBusy while child holds kernel lock, got %v", err)
	}

	// 4. Abruptly kill the child process (SIGKILL / TerminateProcess) so its defer/Close NEVER runs
	// and wal.write.lock remains on disk.
	if err := cmd.Process.Kill(); err != nil {
		t.Fatalf("Process.Kill: %v", err)
	}
	_ = cmd.Wait()

	if _, err := os.Stat(lockPath); err != nil {
		t.Fatalf("expected lockfile to remain on disk after SIGKILL: %v", err)
	}

	// 5. Immediately reopen writable factlog in parent: OS kernel must have auto-released the lock
	// with zero stale-lockfile deadlock!
	t0 := time.Now()
	lg, err := Open(dir)
	if err != nil {
		t.Fatalf("Open after child SIGKILL deadlocked or failed: %v", err)
	}
	defer lg.Close()
	if elapsed := time.Since(t0); elapsed > 2*time.Second {
		t.Fatalf("expected immediate kernel lock recovery after SIGKILL, took %v", elapsed)
	}

	snap, err := lg.AsOf(AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"prod"}})
	if err != nil {
		t.Fatal(err)
	}
	sl, ok := snap.Get("node", "state", "prod")
	if !ok || sl.Winner == nil || sl.Winner.Value != "locked_by_child" {
		t.Fatalf("expected child WAL commit to survive and recover cleanly, got %+v", sl)
	}
}

func TestKernelLockContentionAndCleanRelease(t *testing.T) {
	dir := t.TempDir()
	lockPath := filepath.Join(dir, "custom.write.lock")

	rel1, err := AcquireExclusiveLockFile(lockPath, 200*time.Millisecond)
	if err != nil {
		t.Fatalf("first lock acquisition failed: %v", err)
	}

	// Second contender on the same lockfile must time out with ErrWriterBusy while rel1 holds the handle.
	if rel2, err := AcquireExclusiveLockFile(lockPath, 50*time.Millisecond); !errors.Is(err, ErrWriterBusy) {
		if rel2 != nil {
			rel2()
		}
		rel1()
		t.Fatalf("expected ErrWriterBusy on second handle, got %v", err)
	}

	// Releasing rel1 must allow immediate re-acquisition even though lockPath still exists on disk.
	rel1()
	rel3, err := AcquireExclusiveLockFile(lockPath, 200*time.Millisecond)
	if err != nil {
		t.Fatalf("re-acquisition after release failed: %v", err)
	}
	rel3()
}
