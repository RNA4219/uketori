package index

import (
	"strings"
	"unicode"
)

// CurrentTokenizerVersion identifies the lexical normalization and segmentation policy.
// Segments built with a different version are rejected as accelerated hits and re-scanned safely.
const CurrentTokenizerVersion = "uketori-lex-v1"

// LexicalTokenizer extracts deterministic lexical features from UTF-8 text:
// - ASCII lowercasing (locale-independent)
// - symbol-preserving raw tokens (e.g., c++, foo_bar, v1.2.3, x!=0, 11.0ms)
// - snake_case, kebab-case, and camelCase / PascalCase sub-token splitting
// - CJK rune unigrams and adjacent bigrams
type LexicalTokenizer struct {
	version string
}

// NewLexicalTokenizer returns the version-tagged lexical feature extractor.
func NewLexicalTokenizer() *LexicalTokenizer {
	return &LexicalTokenizer{version: CurrentTokenizerVersion}
}

// Version returns the immutable tokenizer policy version string.
func (t *LexicalTokenizer) Version() string {
	if t == nil || t.version == "" {
		return CurrentTokenizerVersion
	}
	return t.version
}

// Tokenize converts input UTF-8 text into an ordered stream of lexical feature tokens.
func (t *LexicalTokenizer) Tokenize(input string) []string {
	if input == "" {
		return nil
	}
	runes := []rune(input)
	var out []string

	i := 0
	for i < len(runes) {
		if unicode.IsSpace(runes[i]) {
			i++
			continue
		}
		if isCJKRune(runes[i]) {
			start := i
			for i < len(runes) && isCJKRune(runes[i]) {
				i++
			}
			cjkRun := runes[start:i]
			for idx, r := range cjkRun {
				out = append(out, string(r))
				if idx+1 < len(cjkRun) {
					out = append(out, string(cjkRun[idx:idx+2]))
				}
			}
			continue
		}

		// Non-CJK whitespace-free span (stops before whitespace or CJK).
		start := i
		for i < len(runes) && !unicode.IsSpace(runes[i]) && !isCJKRune(runes[i]) {
			i++
		}
		chunk := string(runes[start:i])
		out = appendNonCJKTokens(out, chunk)
	}
	return out
}

// UniqueTokens returns deduplicated tokens sorted in deterministic lexical order.
func (t *LexicalTokenizer) UniqueTokens(input string) []string {
	toks := t.Tokenize(input)
	if len(toks) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(toks))
	uniq := make([]string, 0, len(toks))
	for _, tk := range toks {
		if _, ok := seen[tk]; !ok {
			seen[tk] = struct{}{}
			uniq = append(uniq, tk)
		}
	}
	sortStrings(uniq)
	return uniq
}

func appendNonCJKTokens(dst []string, chunk string) []string {
	trimmed := strings.Trim(chunk, ",;\"'()[]{}")
	if trimmed == "" {
		// Pure punctuation/brackets; keep operator-like tokens if non-delimiter symbols exist.
		raw := asciiLower(chunk)
		if hasOperatorSymbol(raw) {
			return append(dst, raw)
		}
		return dst
	}

	rawLower := asciiLower(trimmed)
	subTokens := splitIdentifierAndCamel(trimmed)

	// Emit raw symbol-preserving or mixedCase-joined token first.
	emittedRaw := false
	if len(subTokens) != 1 || subTokens[0] != rawLower {
		dst = append(dst, rawLower)
		emittedRaw = true
	}

	for _, sub := range subTokens {
		if sub == "" {
			continue
		}
		if emittedRaw && sub == rawLower {
			continue
		}
		dst = append(dst, sub)
	}
	return dst
}

func splitIdentifierAndCamel(s string) []string {
	runes := []rune(s)
	var parts [][]rune
	var cur []rune

	flush := func() {
		if len(cur) > 0 {
			parts = append(parts, cur)
			cur = nil
		}
	}

	for _, r := range runes {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			cur = append(cur, r)
		} else {
			flush()
		}
	}
	flush()

	var out []string
	for _, p := range parts {
		camel := splitCamelRunes(p)
		for _, cr := range camel {
			low := asciiLower(string(cr))
			if low != "" {
				out = append(out, low)
			}
		}
	}
	return out
}

func splitCamelRunes(r []rune) [][]rune {
	if len(r) == 0 {
		return nil
	}
	var out [][]rune
	start := 0
	for i := 1; i < len(r); i++ {
		prev := r[i-1]
		curr := r[i]

		prevLower := isASCIILower(prev) || (unicode.IsLower(prev) && prev >= 0x80)
		prevUpper := isASCIIUpper(prev) || (unicode.IsUpper(prev) && prev >= 0x80)
		currUpper := isASCIIUpper(curr) || (unicode.IsUpper(curr) && curr >= 0x80)
		currLower := isASCIILower(curr) || (unicode.IsLower(curr) && curr >= 0x80)
		prevDigit := unicode.IsDigit(prev)
		currDigit := unicode.IsDigit(curr)

		split := false
		// camelCase: lower -> Upper
		if prevLower && currUpper {
			split = true
		}
		// HTMLParser: Upper -> Upper followed by lower
		if !split && prevUpper && currUpper && i+1 < len(r) {
			nextLower := isASCIILower(r[i+1]) || (unicode.IsLower(r[i+1]) && r[i+1] >= 0x80)
			if nextLower {
				split = true
			}
		}
		// 11ms or v2beta: digit <-> letter boundary
		if !split && ((prevDigit && (currLower || currUpper)) || ((prevLower || prevUpper) && currDigit)) {
			split = true
		}

		if split {
			out = append(out, r[start:i])
			start = i
		}
	}
	out = append(out, r[start:])
	return out
}

func asciiLower(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		b.WriteByte(c)
	}
	return b.String()
}

func isASCIIUpper(r rune) bool { return r >= 'A' && r <= 'Z' }
func isASCIILower(r rune) bool { return r >= 'a' && r <= 'z' }

func hasOperatorSymbol(s string) bool {
	for _, r := range s {
		switch r {
		case '+', '-', '*', '/', '=', '!', '<', '>', '&', '|', '^', '~', '%', '@', '#', '$', ':', '_':
			return true
		}
	}
	return false
}

func isCJKRune(r rune) bool {
	if unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul) {
		return true
	}
	// CJK Symbols & Punctuation, Halfwidth/Fullwidth Katakana & CJK Extensions
	return (r >= 0x3000 && r <= 0x303F) || (r >= 0xFF00 && r <= 0xFFEF)
}

func sortStrings(ss []string) {
	for i := 1; i < len(ss); i++ {
		x := ss[i]
		j := i - 1
		for j >= 0 && ss[j] > x {
			ss[j+1] = ss[j]
			j--
		}
		ss[j+1] = x
	}
}
