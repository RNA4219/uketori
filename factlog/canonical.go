package factlog

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
	"unicode/utf8"
)

var (
	// ErrInvalidUTF8 indicates input bytes are not valid UTF-8 or contain unpaired surrogates.
	ErrInvalidUTF8 = errors.New("factlog: invalid UTF-8 input")
	// ErrDuplicateJSONKey indicates a JSON object contained duplicate keys.
	ErrDuplicateJSONKey = errors.New("factlog: duplicate JSON object key")
	// ErrInvalidJSON indicates malformed JSON, trailing data, or disallowed numeric literals.
	ErrInvalidJSON = errors.New("factlog: invalid JSON payload")
)

const canonicalSchemaVersion uint32 = 1

// OpKind identifies the authoritative fact operation recorded in a WAL transaction.
type OpKind string

const (
	OpAssert  OpKind = "assert"
	OpRetract OpKind = "retract"
)

// Polarity represents explicit truth polarity attached to an atomic fact claim.
const (
	PolarityAffirmative = "affirmative"
	PolarityNegative    = "negative"
	PolarityUncertain   = "uncertain"
)

// FactEvent describes an incoming authoritative assertion or retraction event.
type FactEvent struct {
	FactID              string   `json:"fact_id"`
	Op                  OpKind   `json:"op"`
	Entity              string   `json:"entity"`
	Attribute           string   `json:"attribute"`
	Value               string   `json:"value"`
	CanonicalDecimal    string   `json:"canonical_decimal,omitempty"`
	Unit                string   `json:"unit,omitempty"`
	Polarity            string   `json:"polarity,omitempty"`
	Exception           string   `json:"exception,omitempty"`
	ProvenanceURI       string   `json:"provenance_uri,omitempty"`
	ProvenanceRev       string   `json:"provenance_rev,omitempty"`
	ByteSpan            [2]int64 `json:"byte_span"`
	RawSource           string   `json:"raw_source,omitempty"`
	Source              string   `json:"source,omitempty"`
	AuthorityPriority   int      `json:"authority_priority"`
	Scope               string   `json:"scope"`
	PermissionEpoch           uint64   `json:"permission_epoch,omitempty"`
	DependsOnRevs             []string `json:"depends_on_revs,omitempty"`
	MandatoryExceptionOfFact  string   `json:"mandatory_exception_of_fact,omitempty"`
	ScopedSummaryApproved     bool     `json:"scoped_summary_approved,omitempty"`
	ValidFrom                 int64    `json:"valid_from"`
	ValidTo             int64    `json:"valid_to"`
	ObservedAt          int64    `json:"observed_at,omitempty"`
	PublishedAt         int64    `json:"published_at,omitempty"`
	ExpectedPreviousRev *string  `json:"expected_previous_rev,omitempty"`
}

// FactRevision is an immutable, digest-addressed committed fact revision.
type FactRevision struct {
	Seq                 uint64   `json:"seq"`
	RecordIndex         int      `json:"record_index"`
	FactID              string   `json:"fact_id"`
	Op                  OpKind   `json:"op"`
	Entity              string   `json:"entity"`
	Attribute           string   `json:"attribute"`
	Value               string   `json:"value"`
	CanonicalDecimal    string   `json:"canonical_decimal,omitempty"`
	Unit                string   `json:"unit,omitempty"`
	Polarity            string   `json:"polarity"`
	Exception           string   `json:"exception,omitempty"`
	ProvenanceURI       string   `json:"provenance_uri,omitempty"`
	ProvenanceRev       string   `json:"provenance_rev,omitempty"`
	ByteSpan            [2]int64 `json:"byte_span"`
	RawSource           string   `json:"raw_source,omitempty"`
	Source              string   `json:"source"`
	AuthorityPriority   int      `json:"authority_priority"`
	Scope               string   `json:"scope"`
	PermissionEpoch          uint64   `json:"permission_epoch"`
	DependsOnRevs            []string `json:"depends_on_revs,omitempty"`
	MandatoryExceptionOfFact string   `json:"mandatory_exception_of_fact,omitempty"`
	ScopedSummaryApproved    bool     `json:"scoped_summary_approved,omitempty"`
	ValidFrom                int64    `json:"valid_from"`
	ValidTo             int64    `json:"valid_to"`
	ObservedAt          int64    `json:"observed_at,omitempty"`
	PublishedAt         int64    `json:"published_at,omitempty"`
	PreviousSlotRev     string   `json:"previous_slot_rev,omitempty"`
	RawDigest           string   `json:"raw_digest"`
	CanonicalFactDigest string   `json:"canonical_fact_digest"`
	ScopedBundleDigest  string   `json:"scoped_bundle_digest"`
}

// RevDigest returns the immutable scoped bundle revision identifier (RevisionDigest == ScopedBundleDigest,
// committing to both CanonicalFactDigest and RawDigest).
func (r *FactRevision) RevDigest() string {
	if r == nil {
		return ""
	}
	return r.ScopedBundleDigest
}

// RevisionDigest is an explicit alias for RevDigest (RevisionDigest == ScopedBundleDigest).
func (r *FactRevision) RevisionDigest() string {
	return r.RevDigest()
}

// canonicalEncoder writes length-prefixed, fixed-order, little-endian binary records.
// This is Uketori's typed canonical binary framing (distinct from RFC 8785 JSON lexical canonicalization).
type canonicalEncoder struct {
	buf bytes.Buffer
}

func (e *canonicalEncoder) writeDomain(tag string) {
	e.buf.WriteString(tag)
	e.buf.WriteByte(0)
	e.writeUint32(canonicalSchemaVersion)
}

func (e *canonicalEncoder) writeByte(b byte) {
	e.buf.WriteByte(b)
}

func (e *canonicalEncoder) writeUint32(v uint32) {
	var tmp [4]byte
	binary.LittleEndian.PutUint32(tmp[:], v)
	e.buf.Write(tmp[:])
}

func (e *canonicalEncoder) writeUint64(v uint64) {
	var tmp [8]byte
	binary.LittleEndian.PutUint64(tmp[:], v)
	e.buf.Write(tmp[:])
}

func (e *canonicalEncoder) writeInt64(v int64) {
	e.writeUint64(uint64(v))
}

func (e *canonicalEncoder) writeBytes(b []byte) {
	e.writeUint32(uint32(len(b)))
	e.buf.Write(b)
}

func (e *canonicalEncoder) writeString(s string) {
	e.writeUint32(uint32(len(s)))
	e.buf.WriteString(s)
}

func (e *canonicalEncoder) writeOptionalString(p *string) {
	if p == nil {
		e.writeByte(0)
		return
	}
	e.writeByte(1)
	e.writeString(*p)
}

func (e *canonicalEncoder) writeSortedStrings(ss []string) {
	if len(ss) == 0 {
		e.writeUint32(0)
		return
	}
	cp := append([]string(nil), ss...)
	sort.Strings(cp)
	e.writeUint32(uint32(len(cp)))
	for _, s := range cp {
		e.writeString(s)
	}
}

func (e *canonicalEncoder) sumHex() string {
	sum := sha256.Sum256(e.buf.Bytes())
	return hex.EncodeToString(sum[:])
}

// ComputeRawDigest computes digest (1): domain-separated SHA-256 over raw source excerpt and citation span.
func ComputeRawDigest(rawSource, provenanceURI, provenanceRev string, byteSpan [2]int64) string {
	var enc canonicalEncoder
	enc.writeDomain("uketori:raw:v1")
	enc.writeString(rawSource)
	enc.writeString(provenanceURI)
	enc.writeString(provenanceRev)
	enc.writeInt64(byteSpan[0])
	enc.writeInt64(byteSpan[1])
	return enc.sumHex()
}

// ComputeCanonicalFactDigest computes digest (2): domain-separated SHA-256 over canonical claim value and constraints.
func ComputeCanonicalFactDigest(ev FactEvent) string {
	var enc canonicalEncoder
	enc.writeDomain("uketori:fact:v1")
	enc.writeString(string(ev.Op))
	enc.writeString(ev.FactID)
	enc.writeString(ev.Entity)
	enc.writeString(ev.Attribute)
	enc.writeString(ev.Value)
	enc.writeString(ev.CanonicalDecimal)
	enc.writeString(ev.Unit)
	enc.writeString(ev.Polarity)
	enc.writeString(ev.Exception)
	enc.writeSortedStrings(ev.DependsOnRevs)
	enc.writeString(ev.MandatoryExceptionOfFact)
	return enc.sumHex()
}

// ComputeScopedBundleDigest computes digest (3): domain-separated SHA-256 binding canonical claim, raw provenance span, scope, and epoch.
func ComputeScopedBundleDigest(ev FactEvent, rawDigest, canonicalFactDigest string) string {
	var enc canonicalEncoder
	enc.writeDomain("uketori:bundle:v1")
	enc.writeString(canonicalFactDigest)
	enc.writeString(rawDigest)
	enc.writeString(ev.Scope)
	enc.writeUint64(ev.PermissionEpoch)
	enc.writeString(ev.Source)
	enc.writeInt64(int64(ev.AuthorityPriority))
	enc.writeString(ev.ProvenanceURI)
	enc.writeString(ev.ProvenanceRev)
	enc.writeInt64(ev.ByteSpan[0])
	enc.writeInt64(ev.ByteSpan[1])
	enc.writeSortedStrings(ev.DependsOnRevs)
	enc.writeString(ev.MandatoryExceptionOfFact)
	if ev.ScopedSummaryApproved {
		enc.writeByte(1)
	} else {
		enc.writeByte(0)
	}
	enc.writeInt64(ev.ValidFrom)
	enc.writeInt64(ev.ValidTo)
	return enc.sumHex()
}

// ComputeRequestPayloadDigest computes a deterministic SHA-256 digest over an entire ingest request payload for idempotency checks.
func ComputeRequestPayloadDigest(events []FactEvent) string {
	var enc canonicalEncoder
	enc.writeDomain("uketori:ingest-payload:v1")
	enc.writeUint32(uint32(len(events)))
	for _, ev := range events {
		enc.writeString(ev.FactID)
		enc.writeString(string(ev.Op))
		enc.writeString(ev.Entity)
		enc.writeString(ev.Attribute)
		enc.writeString(ev.Value)
		enc.writeString(ev.CanonicalDecimal)
		enc.writeString(ev.Unit)
		enc.writeString(ev.Polarity)
		enc.writeString(ev.Exception)
		enc.writeString(ev.ProvenanceURI)
		enc.writeString(ev.ProvenanceRev)
		enc.writeInt64(ev.ByteSpan[0])
		enc.writeInt64(ev.ByteSpan[1])
		enc.writeString(ev.RawSource)
		enc.writeString(ev.Source)
		enc.writeInt64(int64(ev.AuthorityPriority))
		enc.writeString(ev.Scope)
		enc.writeUint64(ev.PermissionEpoch)
		enc.writeSortedStrings(ev.DependsOnRevs)
		enc.writeString(ev.MandatoryExceptionOfFact)
		if ev.ScopedSummaryApproved {
			enc.writeByte(1)
		} else {
			enc.writeByte(0)
		}
		enc.writeInt64(ev.ValidFrom)
		enc.writeInt64(ev.ValidTo)
		enc.writeInt64(ev.ObservedAt)
		enc.writeInt64(ev.PublishedAt)
		enc.writeOptionalString(ev.ExpectedPreviousRev)
	}
	return enc.sumHex()
}

// DecodeStrictJSON validates UTF-8, rejects unpaired UTF-16 surrogates, duplicate object keys,
// unknown fields, and trailing data before decoding into dst.
func DecodeStrictJSON(data []byte, dst any) error {
	if !utf8.Valid(data) {
		return ErrInvalidUTF8
	}
	if hasUnpairedUTF16SurrogateEscape(data) {
		return ErrInvalidUTF8
	}
	if err := validateNoDuplicateKeys(data); err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidJSON, err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return fmt.Errorf("%w: unexpected trailing data", ErrInvalidJSON)
	}
	return nil
}

func validateNoDuplicateKeys(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidJSON, err)
	}
	if err := walkJSONToken(dec, tok, ""); err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		return fmt.Errorf("%w: trailing token", ErrInvalidJSON)
	}
	return nil
}

func walkJSONToken(dec *json.Decoder, tok json.Token, fieldName string) error {
	switch v := tok.(type) {
	case json.Delim:
		switch v {
		case '{':
			seen := make(map[string]struct{})
			for dec.More() {
				keyTok, err := dec.Token()
				if err != nil {
					return fmt.Errorf("%w: %v", ErrInvalidJSON, err)
				}
				key, ok := keyTok.(string)
				if !ok {
					return fmt.Errorf("%w: expected string key", ErrInvalidJSON)
				}
				normKey := strings.ToLower(key)
				if _, dup := seen[normKey]; dup {
					return fmt.Errorf("%w: %q", ErrDuplicateJSONKey, key)
				}
				seen[normKey] = struct{}{}
				valTok, err := dec.Token()
				if err != nil {
					return fmt.Errorf("%w: %v", ErrInvalidJSON, err)
				}
				if err := walkJSONToken(dec, valTok, normKey); err != nil {
					return err
				}
			}
			endTok, err := dec.Token()
			if err != nil || endTok != json.Delim('}') {
				return fmt.Errorf("%w: unclosed object", ErrInvalidJSON)
			}
		case '[':
			elemCount := 0
			for dec.More() {
				elemTok, err := dec.Token()
				if err != nil {
					return fmt.Errorf("%w: %v", ErrInvalidJSON, err)
				}
				if err := walkJSONToken(dec, elemTok, ""); err != nil {
					return err
				}
				elemCount++
			}
			endTok, err := dec.Token()
			if err != nil || endTok != json.Delim(']') {
				return fmt.Errorf("%w: unclosed array", ErrInvalidJSON)
			}
			if fieldName == "byte_span" && elemCount != 2 {
				return fmt.Errorf("%w: byte_span must contain exactly 2 integers, got %d", ErrInvalidJSON, elemCount)
			}
		}
	case json.Number:
		s := string(v)
		if strings.EqualFold(s, "nan") || strings.Contains(strings.ToLower(s), "inf") {
			return fmt.Errorf("%w: non-finite number %q", ErrInvalidJSON, s)
		}
		f, err := v.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("%w: out-of-range or non-finite numeric literal %q", ErrInvalidJSON, s)
		}
	}
	return nil
}

func hasUnpairedUTF16SurrogateEscape(data []byte) bool {
	inString := false
	for i := 0; i < len(data); i++ {
		c := data[i]
		if !inString {
			if c == '"' {
				inString = true
			}
			continue
		}
		if c == '"' {
			inString = false
			continue
		}
		if c == '\\' {
			if i+1 >= len(data) {
				return false
			}
			if data[i+1] == 'u' && i+5 < len(data) {
				u1, ok := parseHex4(data[i+2 : i+6])
				if ok && u1 >= 0xD800 && u1 <= 0xDFFF {
					if u1 >= 0xDC00 {
						return true
					}
					if i+11 >= len(data) || data[i+6] != '\\' || data[i+7] != 'u' {
						return true
					}
					u2, ok2 := parseHex4(data[i+8 : i+12])
					if !ok2 || u2 < 0xDC00 || u2 > 0xDFFF {
						return true
					}
					i += 11
					continue
				}
			}
			i++
		}
	}
	return false
}

func parseHex4(b []byte) (uint16, bool) {
	if len(b) != 4 {
		return 0, false
	}
	var out uint16
	for _, c := range b {
		out <<= 4
		switch {
		case c >= '0' && c <= '9':
			out |= uint16(c - '0')
		case c >= 'a' && c <= 'f':
			out |= uint16(c-'a') + 10
		case c >= 'A' && c <= 'F':
			out |= uint16(c-'A') + 10
		default:
			return 0, false
		}
	}
	return out, true
}
