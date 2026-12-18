package factlog

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"unicode/utf8"
)

var (
	// ErrCorruptWAL indicates a checksum, hash-chain, framing, or length-limit violation in the WAL.
	ErrCorruptWAL = errors.New("factlog: corrupt WAL detected (fail-closed)")
)

const (
	walMagicHeader       = "UKWAL001"
	walFrameHeaderLen    = 17
	MaxFramePayloadBytes = 16 * 1024 * 1024
	zeroHash64           = "0000000000000000000000000000000000000000000000000000000000000000"
)

const (
	frameBegin  uint8 = 1
	frameRecord uint8 = 2
	frameEnd    uint8 = 3
)

type walRecordKind string

const (
	walRecordFact  walRecordKind = "fact"
	walRecordEpoch walRecordKind = "epoch"
	walRecordPurge walRecordKind = "purge"
)

type walBeginPayload struct {
	Type          string `json:"type"`
	Seq           uint64 `json:"seq"`
	PrevHash      string `json:"prev_hash"`
	ClientEventID string `json:"client_event_id,omitempty"`
	PayloadDigest string `json:"payload_digest,omitempty"`
}

type walRecordPayload struct {
	Type   string        `json:"type"`
	Seq    uint64        `json:"seq"`
	Index  int           `json:"index"`
	Kind   walRecordKind `json:"kind"`
	Fact   *FactRevision `json:"fact,omitempty"`
	Scope  string        `json:"scope,omitempty"`
	Epoch  uint64        `json:"epoch,omitempty"`
	FactID string        `json:"fact_id,omitempty"`
	Reason string        `json:"reason,omitempty"`
}

type walEndPayload struct {
	Type          string `json:"type"`
	Seq           uint64 `json:"seq"`
	RecordCount   int    `json:"record_count"`
	RecordsDigest string `json:"records_digest"`
	TxHash        string `json:"tx_hash"`
}

type committedTx struct {
	Seq           uint64
	PrevHash      string
	TxHash        string
	ClientEventID string
	PayloadDigest string
	Records       []walRecordPayload
}

type walEngine struct {
	path         string
	file         *os.File
	readOnly     bool
	lastSeq      uint64
	lastTxHash   string
	truncatedOff int64
	didTruncate  bool
}

func openWAL(path string, readOnly bool) (*walEngine, []committedTx, error) {
	var f *os.File
	var err error
	if readOnly {
		f, err = os.Open(path)
		if errors.Is(err, os.ErrNotExist) {
			return &walEngine{
				path:       path,
				readOnly:   true,
				lastSeq:    0,
				lastTxHash: zeroHash64,
			}, nil, nil
		}
	} else {
		f, err = os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	}
	if err != nil {
		return nil, nil, err
	}

	w := &walEngine{
		path:       path,
		file:       f,
		readOnly:   readOnly,
		lastSeq:    0,
		lastTxHash: zeroHash64,
	}
	txs, err := w.recover(!readOnly)
	if err != nil {
		_ = f.Close()
		return nil, nil, err
	}
	return w, txs, nil
}

func (w *walEngine) close() error {
	if w.file == nil {
		return nil
	}
	err := w.file.Close()
	w.file = nil
	return err
}

func (w *walEngine) verifyAll() error {
	if w.file == nil {
		return nil
	}
	_, err := w.scan(false)
	return err
}

func (w *walEngine) recover(allowTailTruncate bool) ([]committedTx, error) {
	info, err := w.file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() == 0 {
		if !w.readOnly {
			if _, err := w.file.WriteAt([]byte(walMagicHeader), 0); err != nil {
				return nil, err
			}
			if err := w.file.Sync(); err != nil {
				return nil, err
			}
		}
		return nil, nil
	}
	return w.scan(allowTailTruncate)
}

func (w *walEngine) scan(allowTailTruncate bool) ([]committedTx, error) {
	data, err := os.ReadFile(w.path)
	if err != nil {
		return nil, err
	}
	fileSize := int64(len(data))
	if fileSize == 0 {
		return nil, nil
	}
	if fileSize < int64(len(walMagicHeader)) || string(data[:len(walMagicHeader)]) != walMagicHeader {
		return nil, fmt.Errorf("%w: invalid WAL magic header", ErrCorruptWAL)
	}

	offset := int64(len(walMagicHeader))
	expectedSeq := uint64(1)
	expectedPrevHash := zeroHash64
	var txs []committedTx

	truncateTail := func(txStart int64) ([]committedTx, error) {
		if !allowTailTruncate {
			return nil, fmt.Errorf("%w: incomplete trailing transaction at offset %d", ErrCorruptWAL, txStart)
		}
		if err := w.file.Truncate(txStart); err != nil {
			return nil, err
		}
		if err := w.file.Sync(); err != nil {
			return nil, err
		}
		if _, err := w.file.Seek(txStart, io.SeekStart); err != nil {
			return nil, err
		}
		w.truncatedOff = txStart
		w.didTruncate = true
		w.lastSeq = expectedSeq - 1
		w.lastTxHash = expectedPrevHash
		return txs, nil
	}

	for offset < fileSize {
		txStartOffset := offset

		// Read FrameBegin
		if fileSize-offset < walFrameHeaderLen {
			return truncateTail(txStartOffset)
		}
		fType, fSeq, pLen, fCRC := decodeFrameHeader(data[offset : offset+walFrameHeaderLen])
		if pLen > MaxFramePayloadBytes {
			return nil, fmt.Errorf("%w: BEGIN payload length %d exceeds max %d", ErrCorruptWAL, pLen, MaxFramePayloadBytes)
		}
		frameEndOff := offset + walFrameHeaderLen + int64(pLen)
		if frameEndOff > fileSize {
			return truncateTail(txStartOffset)
		}
		payload := data[offset+walFrameHeaderLen : frameEndOff]
		if computeFrameCRC(data[offset:offset+13], payload) != fCRC {
			if frameEndOff == fileSize {
				return truncateTail(txStartOffset)
			}
			return nil, fmt.Errorf("%w: BEGIN frame CRC32 mismatch at offset %d", ErrCorruptWAL, offset)
		}
		if fType != frameBegin || fSeq != expectedSeq || !utf8.Valid(payload) {
			return nil, fmt.Errorf("%w: expected BEGIN(seq=%d) at offset %d, got type=%d seq=%d", ErrCorruptWAL, expectedSeq, offset, fType, fSeq)
		}
		var begin walBeginPayload
		if err := DecodeStrictJSON(bytes.TrimSuffix(payload, []byte("\n")), &begin); err != nil {
			return nil, fmt.Errorf("%w: invalid BEGIN JSON at offset %d: %v", ErrCorruptWAL, offset, err)
		}
		if begin.Type != "BEGIN" || begin.Seq != expectedSeq || begin.PrevHash != expectedPrevHash {
			return nil, fmt.Errorf("%w: BEGIN chain mismatch at seq=%d (got seq=%d prev=%s want prev=%s)", ErrCorruptWAL, expectedSeq, begin.Seq, begin.PrevHash, expectedPrevHash)
		}
		offset = frameEndOff

		// Read records until FrameEnd
		var records []walRecordPayload
		var rawRecordPayloads [][]byte
		committed := false

		for !committed {
			if fileSize-offset < walFrameHeaderLen {
				return truncateTail(txStartOffset)
			}
			rType, rSeq, rLen, rCRC := decodeFrameHeader(data[offset : offset+walFrameHeaderLen])
			if rLen > MaxFramePayloadBytes {
				return nil, fmt.Errorf("%w: frame payload length %d exceeds max %d", ErrCorruptWAL, rLen, MaxFramePayloadBytes)
			}
			rEndOff := offset + walFrameHeaderLen + int64(rLen)
			if rEndOff > fileSize {
				return truncateTail(txStartOffset)
			}
			rPayload := data[offset+walFrameHeaderLen : rEndOff]
			if computeFrameCRC(data[offset:offset+13], rPayload) != rCRC {
				if rEndOff == fileSize && rType != frameEnd {
					return truncateTail(txStartOffset)
				}
				return nil, fmt.Errorf("%w: frame CRC32 mismatch at offset %d (seq=%d)", ErrCorruptWAL, offset, expectedSeq)
			}
			if rSeq != expectedSeq || !utf8.Valid(rPayload) {
				return nil, fmt.Errorf("%w: sequence/UTF-8 mismatch inside txn %d at offset %d", ErrCorruptWAL, expectedSeq, offset)
			}

			switch rType {
			case frameRecord:
				var rec walRecordPayload
				if err := DecodeStrictJSON(bytes.TrimSuffix(rPayload, []byte("\n")), &rec); err != nil {
					return nil, fmt.Errorf("%w: invalid RECORD JSON at offset %d: %v", ErrCorruptWAL, offset, err)
				}
				if rec.Type != "RECORD" || rec.Seq != expectedSeq || rec.Index != len(records) {
					return nil, fmt.Errorf("%w: RECORD index/seq mismatch in txn %d", ErrCorruptWAL, expectedSeq)
				}
				cp := append([]byte(nil), rPayload...)
				rawRecordPayloads = append(rawRecordPayloads, cp)
				records = append(records, rec)
				offset = rEndOff

			case frameEnd:
				var end walEndPayload
				if err := DecodeStrictJSON(bytes.TrimSuffix(rPayload, []byte("\n")), &end); err != nil {
					return nil, fmt.Errorf("%w: invalid END JSON at offset %d: %v", ErrCorruptWAL, offset, err)
				}
				wantRecDigest := computeRecordsDigest(rawRecordPayloads)
				wantTxHash := computeTxHash(expectedSeq, expectedPrevHash, wantRecDigest)
				if end.Type != "END" || end.Seq != expectedSeq || end.RecordCount != len(records) ||
					end.RecordsDigest != wantRecDigest || end.TxHash != wantTxHash {
					return nil, fmt.Errorf("%w: END digest/count mismatch in txn %d", ErrCorruptWAL, expectedSeq)
				}
				txs = append(txs, committedTx{
					Seq:           expectedSeq,
					PrevHash:      expectedPrevHash,
					TxHash:        wantTxHash,
					ClientEventID: begin.ClientEventID,
					PayloadDigest: begin.PayloadDigest,
					Records:       records,
				})
				expectedPrevHash = wantTxHash
				expectedSeq++
				offset = rEndOff
				committed = true

			default:
				return nil, fmt.Errorf("%w: unexpected frame type %d inside txn %d", ErrCorruptWAL, rType, expectedSeq)
			}
		}
	}

	if !w.readOnly && w.file != nil {
		if _, err := w.file.Seek(offset, io.SeekStart); err != nil {
			return nil, err
		}
	}
	w.lastSeq = expectedSeq - 1
	w.lastTxHash = expectedPrevHash
	return txs, nil
}

func (w *walEngine) appendTx(clientEventID, payloadDigest string, records []walRecordPayload) (committedTx, error) {
	if w.readOnly || w.file == nil {
		return committedTx{}, errors.New("factlog: WAL is read-only or closed")
	}
	if len(records) == 0 {
		return committedTx{}, errors.New("factlog: cannot commit empty WAL transaction")
	}
	seq := w.lastSeq + 1
	prevHash := w.lastTxHash

	var txBuf bytes.Buffer

	beginObj := walBeginPayload{
		Type:          "BEGIN",
		Seq:           seq,
		PrevHash:      prevHash,
		ClientEventID: clientEventID,
		PayloadDigest: payloadDigest,
	}
	beginBytes, err := marshalJSONLine(beginObj)
	if err != nil {
		return committedTx{}, err
	}
	if err := writeFrame(&txBuf, frameBegin, seq, beginBytes); err != nil {
		return committedTx{}, err
	}

	rawRecordPayloads := make([][]byte, 0, len(records))
	finalRecords := make([]walRecordPayload, len(records))
	for i := range records {
		rec := records[i]
		rec.Type = "RECORD"
		rec.Seq = seq
		rec.Index = i
		finalRecords[i] = rec
		recBytes, err := marshalJSONLine(rec)
		if err != nil {
			return committedTx{}, err
		}
		if err := writeFrame(&txBuf, frameRecord, seq, recBytes); err != nil {
			return committedTx{}, err
		}
		rawRecordPayloads = append(rawRecordPayloads, recBytes)
	}

	recordsDigest := computeRecordsDigest(rawRecordPayloads)
	txHash := computeTxHash(seq, prevHash, recordsDigest)
	endObj := walEndPayload{
		Type:          "END",
		Seq:           seq,
		RecordCount:   len(finalRecords),
		RecordsDigest: recordsDigest,
		TxHash:        txHash,
	}
	endBytes, err := marshalJSONLine(endObj)
	if err != nil {
		return committedTx{}, err
	}
	if err := writeFrame(&txBuf, frameEnd, seq, endBytes); err != nil {
		return committedTx{}, err
	}

	if _, err := w.file.Seek(0, io.SeekEnd); err != nil {
		return committedTx{}, err
	}
	if _, err := w.file.Write(txBuf.Bytes()); err != nil {
		return committedTx{}, err
	}
	if err := w.file.Sync(); err != nil {
		return committedTx{}, err
	}

	w.lastSeq = seq
	w.lastTxHash = txHash
	return committedTx{
		Seq:           seq,
		PrevHash:      prevHash,
		TxHash:        txHash,
		ClientEventID: clientEventID,
		PayloadDigest: payloadDigest,
		Records:       finalRecords,
	}, nil
}

func marshalJSONLine(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func writeFrame(dst *bytes.Buffer, fType uint8, seq uint64, payload []byte) error {
	if len(payload) > MaxFramePayloadBytes {
		return fmt.Errorf("%w: frame payload length %d exceeds max %d", ErrCorruptWAL, len(payload), MaxFramePayloadBytes)
	}
	var hdr [walFrameHeaderLen]byte
	hdr[0] = fType
	binary.LittleEndian.PutUint64(hdr[1:9], seq)
	binary.LittleEndian.PutUint32(hdr[9:13], uint32(len(payload)))
	crc := computeFrameCRC(hdr[:13], payload)
	binary.LittleEndian.PutUint32(hdr[13:17], crc)
	dst.Write(hdr[:])
	dst.Write(payload)
	return nil
}

func decodeFrameHeader(hdr []byte) (fType uint8, seq uint64, payloadLen uint32, crc uint32) {
	fType = hdr[0]
	seq = binary.LittleEndian.Uint64(hdr[1:9])
	payloadLen = binary.LittleEndian.Uint32(hdr[9:13])
	crc = binary.LittleEndian.Uint32(hdr[13:17])
	return
}

func computeFrameCRC(hdrPrefix13, payload []byte) uint32 {
	h := crc32.NewIEEE()
	_, _ = h.Write(hdrPrefix13)
	_, _ = h.Write(payload)
	return h.Sum32()
}

func computeRecordsDigest(rawRecords [][]byte) string {
	var enc canonicalEncoder
	enc.writeDomain("uketori:wal-records:v1")
	enc.writeUint32(uint32(len(rawRecords)))
	for _, r := range rawRecords {
		enc.writeBytes(r)
	}
	return enc.sumHex()
}

func computeTxHash(seq uint64, prevHash, recordsDigest string) string {
	h := sha256.New()
	h.Write([]byte("uketori:wal-tx:v1\x00"))
	var seqBuf [8]byte
	binary.LittleEndian.PutUint64(seqBuf[:], seq)
	h.Write(seqBuf[:])
	h.Write([]byte(prevHash))
	h.Write([]byte{0})
	h.Write([]byte(recordsDigest))
	sum := h.Sum(nil)
	return hex.EncodeToString(sum)
}
