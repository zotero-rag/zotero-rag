//! Functions and structs to handle fonts in PDFs.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::LazyLock;

use lopdf::{Dictionary, Document, Object};
use ordered_float::OrderedFloat;

use crate::math::{from_cmex, from_cmmi, from_cmsy, from_msbm};
use crate::parse::{PageID, PdfError};

/// Size bound for CMaps, to avoid memory overflow from malformed PDFs.
const MAX_CMAP_ENTRIES: usize = 8192;
/// Maximum number of `begincodespacerange` entries accepted in a single CMap.
const MAX_CODESPACE_RANGES: usize = 1024;

/// Fraction of a font's space width used as the `TJ` gap threshold: a negative adjustment whose
/// magnitude exceeds this fraction of the space width is emitted as a space. See the heuristics in
/// the [`DEFAULT_SPACE_WIDTH`] docs.
pub(crate) const SPACE_WIDTH_FRACTION: f32 = 0.4;

/// To detect word boundaries by kerning, we need the width of a space character in the font. If, in
/// a `TJ` array, an adjustment is negative and comparable to the width of a space, we emit one. We
/// use [`SPACE_WIDTH_FRACTION`] of the font's space width, since "how big must a gap be to read as a
/// word break" is font-relative.
///
/// Heuristically, the typical interword space widths are anywhere in 250 (Times) to 333 (Computer
/// Modern Roman 10; CMR9 is 342) to 600 (Courier), and kern magnitudes are under 150. So a threshold
/// in 0.3x - 0.5x (of the space width) should separate the two quite well.
///
/// Since `pdflatex` is more aggressive with its use of adjustment instead of space glyphs, we use
/// 333 (Computer Modern Roman) as the fallback space width in case we don't find it in the font's
/// dictionary.
pub(crate) const DEFAULT_SPACE_WIDTH: f32 = 333.0;

/// A struct to keep track of font size changes. This includes all the metadata you might need
/// about font changes. The primary purpose of this is to track sections, subsections, etc., but
/// the additional metadata here can also be used to chunk text by section.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub(crate) struct FontSizeMarker {
    /// 0-indexed page number. Initialized after the full PDF is parsed.
    pub page_number: usize,
    /// Byte index into the extracted text
    pub byte_index: usize,
    /// The font size in points
    pub font_size: OrderedFloat<f32>,
    /// Font name (e.g., "CMR10", "CMBX12")
    pub font_name: String,
}

/// A type to convert from bytes in math fonts to LaTeX code
type ByteTransformFn = fn(u8) -> Option<std::borrow::Cow<'static, str>>;

/// A zero-allocation iterator that decodes PDF literal-string escape sequences into character
/// codes.
pub(crate) struct IterCodepoints<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> IterCodepoints<'a> {
    /// Create an iterator over the decoded character codes in a PDF literal string.
    ///
    /// # Arguments
    ///
    /// * `bytes` - The bytes between the literal string's parentheses.
    ///
    /// # Returns
    ///
    /// An iterator that decodes escaped control characters, delimiters, octal codes, and line
    /// continuations without allocating.
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
}

impl Iterator for IterCodepoints<'_> {
    type Item = u8;

    fn next(&mut self) -> Option<u8> {
        loop {
            let &byte = self.bytes.get(self.pos)?;
            self.pos += 1;
            if byte != b'\\' {
                return Some(byte);
            }

            let Some(&escaped) = self.bytes.get(self.pos) else {
                return Some(b'\\');
            };
            self.pos += 1;

            match escaped {
                b'n' => return Some(b'\n'),
                b'r' => return Some(b'\r'),
                b't' => return Some(b'\t'),
                b'b' => return Some(0x08),
                b'f' => return Some(0x0c),
                b'\n' => {}
                b'\r' => {
                    if self.bytes.get(self.pos) == Some(&b'\n') {
                        self.pos += 1;
                    }
                }
                b'0'..=b'7' => {
                    let mut value = escaped - b'0';
                    let mut digits = 1;
                    while digits < 3 {
                        let Some(&digit @ b'0'..=b'7') = self.bytes.get(self.pos) else {
                            break;
                        };
                        // ISO 32000-1:2008, §7.3.4.2, "Literal strings", specifies that
                        // high-order overflow in three-digit octal escapes is ignored.
                        value = value.wrapping_mul(8).wrapping_add(digit - b'0');
                        self.pos += 1;
                        digits += 1;
                    }
                    return Some(value);
                }
                _ => return Some(escaped),
            }
        }
    }
}

/// A lazy-loaded hashmap storing conversions from math fonts to LaTeX code
/// Handles most common math fonts, but does not yet support specialized math fonts.
pub(crate) static FONT_TRANSFORMS: LazyLock<HashMap<&'static str, ByteTransformFn>> =
    LazyLock::new(|| {
        let mut m: HashMap<&'static str, ByteTransformFn> = HashMap::new();

        m.insert("CMMI5", from_cmmi);
        m.insert("CMMI6", from_cmmi);
        m.insert("CMMI7", from_cmmi);
        m.insert("CMMI8", from_cmmi);
        m.insert("CMMI9", from_cmmi);
        m.insert("CMMI10", from_cmmi);
        m.insert("CMMI12", from_cmmi);

        m.insert("CMSY5", from_cmsy);
        m.insert("CMSY6", from_cmsy);
        m.insert("CMSY7", from_cmsy);
        m.insert("CMSY8", from_cmsy);
        m.insert("CMSY9", from_cmsy);
        m.insert("CMSY10", from_cmsy);

        m.insert("CMEX10", from_cmex);

        m.insert("MSBM5", from_msbm);
        m.insert("MSBM6", from_msbm);
        m.insert("MSBM7", from_msbm);
        m.insert("MSBM8", from_msbm);
        m.insert("MSBM9", from_msbm);
        m.insert("MSBM10", from_msbm);

        m
    });

/// The mappings of a ToUnicode CMap. For now, we do not support other kinds of CMaps.
pub(crate) type CMap = HashMap<String, String>;

/// Set all bits in `lo..=hi` (inclusive) in a 256-bit byte bitmap.
const fn set_byte_range(bits: &mut [u64; 4], lo: u8, hi: u8) {
    let mut b = lo;
    loop {
        bits[(b >> 6) as usize] |= 1_u64 << (b & 63);
        if b == hi {
            break;
        }
        b += 1;
    }
}

/// Test whether bit `b` is set in a 256-bit byte bitmap.
const fn test_byte(bits: &[u64; 4], b: u8) -> bool {
    (bits[(b >> 6) as usize] & (1_u64 << (b & 63))) != 0
}

/// A single inclusive byte-wise codespace range from a CMap's `begincodespacerange` block
/// (ISO 32000-1:2008, Section 9.7.6.3).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CodespaceRange {
    /// A one-byte range `<lo> <hi>` matching `lo <= b <= hi`.
    OneByte {
        /// Inclusive lower byte bound.
        lo: u8,
        /// Inclusive upper byte bound.
        hi: u8,
    },
    /// A two-byte range `<lo_hi lo_lo> <hi_hi hi_lo>` matching each byte independently:
    /// `lo[0] <= b0 <= hi[0]` and `lo[1] <= b1 <= hi[1]`.
    TwoByte {
        /// Inclusive lower byte bounds `[hi_byte, lo_byte]`.
        lo: [u8; 2],
        /// Inclusive upper byte bounds `[hi_byte, lo_byte]`.
        hi: [u8; 2],
    },
}

/// Bit-packed O(1) lookup table compiled from a CMap's `begincodespacerange` entries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CodespaceTable {
    /// Bit `b` is set if `b` belongs to a 1-byte codespace range.
    one_byte: [u64; 4],
    /// Bit `b0` is set if `b0` is a valid lead byte of any 2-byte codespace range.
    two_byte_lead: [u64; 4],
    /// Bit `b1` of `two_byte[b0]` is set if `(b0, b1)` belongs to a 2-byte codespace range.
    two_byte: [[u64; 4]; 256],
}

impl CodespaceTable {
    /// Compile a slice of codespace ranges into an O(1) lookup table.
    pub(crate) fn from_ranges(ranges: &[CodespaceRange]) -> Box<Self> {
        let mut table = Box::new(Self {
            one_byte: [0; 4],
            two_byte_lead: [0; 4],
            two_byte: [[0; 4]; 256],
        });
        for &range in ranges {
            match range {
                CodespaceRange::OneByte { lo, hi } => {
                    set_byte_range(&mut table.one_byte, lo, hi);
                }
                CodespaceRange::TwoByte { lo, hi } => {
                    set_byte_range(&mut table.two_byte_lead, lo[0], hi[0]);
                    let mut mask = [0_u64; 4];
                    set_byte_range(&mut mask, lo[1], hi[1]);
                    let mut b0 = lo[0];
                    loop {
                        for (dst, src) in table.two_byte[usize::from(b0)].iter_mut().zip(mask) {
                            *dst |= src;
                        }
                        if b0 == hi[0] {
                            break;
                        }
                        b0 += 1;
                    }
                }
            }
        }
        table
    }

    /// Return whether `b` belongs to a one-byte codespace range.
    pub(crate) const fn matches_one_byte(&self, b: u8) -> bool {
        test_byte(&self.one_byte, b)
    }

    /// Return whether `b0` is a valid lead byte of any two-byte codespace range.
    pub(crate) const fn is_two_byte_lead(&self, b0: u8) -> bool {
        test_byte(&self.two_byte_lead, b0)
    }

    /// Return whether `(b0, b1)` belongs to a two-byte codespace range.
    pub(crate) const fn matches_two_byte(&self, b0: u8, b1: u8) -> bool {
        test_byte(&self.two_byte[b0 as usize], b1)
    }
}

/// Result of parsing a `ToUnicode` CMap stream.
#[derive(Debug)]
pub(crate) struct ParsedCMap {
    /// Character code (lowercase hex) to Unicode mappings.
    pub(crate) mappings: CMap,
    /// The character code mapped to ASCII space (U+0020), if present.
    pub(crate) space_cid: Option<i64>,
    /// Inclusive codespace ranges parsed from `begincodespacerange` blocks, if present.
    pub(crate) codespace_ranges: Vec<CodespaceRange>,
}

/// How to segment character code byte streams for a `ToUnicode` CMap.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CMapCodeWidth {
    /// All character codes are one byte (two hex digits).
    OneByte,
    /// All character codes are two bytes (four hex digits), the common `Identity-H`/`V` case.
    TwoByte,
    /// Variable-length codespace table compiled from `begincodespacerange` (both 1- and 2-byte).
    Codespace(Box<CodespaceTable>),
    /// Fallback when `begincodespacerange` is absent (or does not cover `mappings`'s key widths)
    /// and `ToUnicode` contains both 1- and 2-byte keys.
    Mixed,
}

impl CMapCodeWidth {
    /// Determine how to segment character codes for a `Type0` font's `ToUnicode` CMap.
    ///
    /// `Identity-H` and `Identity-V` encodings always use two-byte character codes
    /// (ISO 32000-1:2008, Section 9.7.5.2), regardless of `begincodespacerange`. For other
    /// encodings, `begincodespacerange` is used when present and covers every 1- or 2-byte key
    /// width present in `mappings`; otherwise widths are inferred from `mappings`.
    pub(crate) fn resolve(
        codespace_ranges: &[CodespaceRange],
        mappings: &CMap,
        is_identity_encoding: bool,
    ) -> Self {
        if is_identity_encoding {
            return Self::TwoByte;
        }

        let mut map_has_one_byte = false;
        let mut map_has_two_byte = false;
        for key in mappings.keys() {
            match key.len() {
                2 => map_has_one_byte = true,
                4 => map_has_two_byte = true,
                _ => {}
            }
            if map_has_one_byte && map_has_two_byte {
                break;
            }
        }

        if !codespace_ranges.is_empty() {
            let cs_has_one_byte = codespace_ranges
                .iter()
                .any(|r| matches!(r, CodespaceRange::OneByte { .. }));
            let cs_has_two_byte = codespace_ranges
                .iter()
                .any(|r| matches!(r, CodespaceRange::TwoByte { .. }));

            // Use `begincodespacerange` only when it declares every 1- or 2-byte key width
            // present in `mappings`, so an inaccurate codespace declaration does not drop text.
            let covers_mapped_widths =
                (!map_has_one_byte || cs_has_one_byte) && (!map_has_two_byte || cs_has_two_byte);
            if covers_mapped_widths {
                return match (cs_has_one_byte, cs_has_two_byte) {
                    (true, false) => Self::OneByte,
                    (false, true) => Self::TwoByte,
                    _ => Self::Codespace(CodespaceTable::from_ranges(codespace_ranges)),
                };
            }
        }

        match (map_has_one_byte, map_has_two_byte) {
            (true, true) => Self::Mixed,
            (true, false) => Self::OneByte,
            (false, _) => Self::TwoByte,
        }
    }
}

/// The type of encoding used by a font.
#[derive(Clone, Debug)]
pub(crate) enum FontEncoding {
    /// A simple font whose character codes are one byte wide.
    Simple {
        /// The character-code-to-Unicode mappings parsed from the optional `ToUnicode` CMap.
        mappings: Option<CMap>,
        /// The character code that maps to a space (U+0020), if the CMap defines one.
        space_code: Option<i64>,
    },
    /// CID-keyed, or glyph ID-encoded font. For this encoding, the font usually is a subsetted
    /// embedded font (i.e., a CID-keyed subset of a font that's embedded), and we need to check
    /// the `ToUnicode` CMap for that font. Predefined non-ToUnicode Adobe CID CMaps and 3/4-byte
    /// codes are not directly interpreted; decoding relies on the `ToUnicode` CMap keys.
    CIDKeyed {
        /// The char-code-to-Unicode mappings parsed from the `ToUnicode` CMap.
        mappings: CMap,
        /// The char code that maps to a space (U+0020), if the CMap defines one.
        space_cid: Option<i64>,
        /// The source code byte width(s) present in `mappings`.
        code_width: CMapCodeWidth,
    },
    /// A CID-keyed font with no `ToUnicode` CMap. Text in such fonts cannot be reliably
    /// extracted, so instead of erroring out, the parser skips text set in these fonts and
    /// records how much was skipped.
    Unmappable,
}

/// Given a PDF `Document` reference, a page ID, and a font key (e.g., "F19"), return the font
/// object.
///
/// # Arguments
///
/// * `doc` - The `lopdf::Document` object.
/// * `page_id` - The `lopdf` page ID. Different pages can have different font dictionaries,
///   otherwise operations such as joining PDFs would be more complicated than they already are.
/// * `font_key` - The font key as used in the PDF content stream.
///
/// # Returns
///
/// A `HashMap` with string keys mapping to `lopdf::Object` references.
///
/// # Errors
///
/// * `PdfError::PageFontError` if getting page fonts failed.
/// * `PdfError::FontNotFound` if the font key does not exist.
///
/// # Panics
///
/// * If any of the keys in the font dictionary are not valid UTF-8.
pub(crate) fn get_font<'a>(
    doc: &'a Document,
    page_id: PageID,
    font_key: &str,
) -> Result<HashMap<&'a str, &'a Object>, PdfError> {
    // Get the font dictionary for the page
    let fonts = doc
        .get_page_fonts(page_id)
        .map_err(|_| PdfError::PageFontError)?;

    let font_obj = fonts
        .get(font_key.as_bytes())
        .ok_or(PdfError::FontNotFound(font_key.into()))?;
    let font_hash = font_obj.as_hashmap();

    font_hash
        .iter()
        .map(|(k, v)| {
            let key_str = std::str::from_utf8(k)?;
            Ok((key_str, v))
        })
        .collect::<Result<_, _>>()
}

/// Parse a single `beginbfchar`..`endbfchar` block, assuming the enclosing keywords have been
/// stripped out.
///
/// # Arguments
///
/// * `csrange` - String slice of the block, excluding the `beginbfchar` and `endbfchar` markers.
/// * `font_key` - The key for the current font being parsed, used for logging.
/// * `cmap` - Mutable reference to a map where the parsed mappings will be inserted.
///
/// # Errors
///
/// * `PdfError::EncodingError` in the following cases:
///     * The range contains invalid UTF-8 characters.
///     * A mapping contains invalid UTF-16 code units.
///     * The CMap exceeds the maximum allowed entries (8192)
fn parse_bfchar_block(
    csrange: &str,
    font_key: &str,
    cmap: &mut HashMap<String, String>,
    space_cid: &mut Option<i64>,
) -> Result<(), PdfError> {
    let lines = csrange.split('\n');

    // Within the CMap, each line has the following form:
    //   <001B> <0041>
    // In this case, the 2-byte CID 001B maps to U+0041.
    for line in lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != 2 {
            log::warn!(
                "In CMap for {font_key}, unexpected line with {} tokens.",
                parts.len()
            );
            continue;
        }

        let cid = parts[0].trim_matches(|c| c == '<' || c == '>');

        // In some cases, `parts[1]` can have multiple Unicode code points. This is
        // sometimes done to handle ligatures, among others. For example, the ligature
        // `ff` is represented as two U+066 code points.
        let code_units: Vec<u16> = parts[1]
            .trim_matches(|c| c == '<' || c == '>')
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u16::from_str_radix(std::str::from_utf8(chunk).unwrap(), 16))
            .collect::<Result<_, _>>()
            .map_err(|_| PdfError::InvalidUtf8)?;

        let unicode: String = char::decode_utf16(code_units)
            .map(|r| r.map_err(|e| PdfError::EncodingError(format!("Invalid UTF-16: {e}"))))
            .collect::<Result<_, _>>()?;

        if unicode == " " {
            *space_cid = i64::from_str_radix(cid, 16).ok().or(*space_cid);
        }
        cmap.insert(cid.to_string().to_lowercase(), unicode);
        if cmap.len() > MAX_CMAP_ENTRIES {
            return Err(PdfError::EncodingError(format!(
                "CMap for {font_key} exceeds maximum allowed entries."
            )));
        }
    }

    Ok(())
}

/// Parse a single `beginbfrange`..`endbfrange` block, assuming the enclosing keywords have been
/// stripped out.
///
/// # Arguments
///
/// * `csrange` - String slice of the block, excluding the `beginbfrange` and `endbfrange` markers.
/// * `font_key` - The key for the current font being parsed, used for logging.
/// * `cmap` - Mutable reference to a map where the parsed mappings will be inserted.
///
/// # Errors
///
/// * `PdfError::EncodingError` in the following cases:
///     * The range contains arrays (currently unsupported).
///     * The range contains an invalid UTF-16 CID.
///     * The range contains invalid UTF-8 characters.
///     * Any of the specified ranges contains an end index that overflows, disallowed by the spec.
///     * The CMap contains more than 8192 entries (heuristically chosen).
fn parse_bfrange_block(
    csrange: &str,
    font_key: &str,
    cmap: &mut HashMap<String, String>,
    space_cid: &mut Option<i64>,
) -> Result<(), PdfError> {
    let lines = csrange.split('\n');

    // Within the CMap, each line has the following form:
    //   <000B> <000C> <0028>
    // In this case, we have:
    //   * CID 000B -> U+0028
    //   * CID 000C -> U+0029
    for line in lines {
        if line.contains('[') {
            log::error!("CMaps with `bfrange`s that contain arrays are not yet supported.");
            return Err(PdfError::EncodingError(
                "Unsupported CID map with arrays in range.".into(),
            ));
        }

        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != 3 {
            log::warn!(
                "In CMap for {font_key}, unexpected line with {} tokens.",
                parts.len()
            );
            continue;
        }

        let start_cid = parts[0].trim_matches(|c| c == '<' || c == '>');
        let end_cid = parts[1].trim_matches(|c| c == '<' || c == '>');

        let start_cid_u16 = u16::from_str_radix(start_cid, 16).map_err(|_| {
            PdfError::EncodingError(format!(
                "In CMap for {font_key}, CID {start_cid} was not valid UTF-16"
            ))
        })?;
        let end_cid_u16 = u16::from_str_radix(end_cid, 16).map_err(|_| {
            PdfError::EncodingError(format!(
                "In CMap for {font_key}, CID {end_cid} was not valid UTF-16"
            ))
        })?;

        // Again, parts[2] can have multiple UTF-16BE code units. In this case, for each
        // consecutive code in the source code range, we increment the last byte of the
        // string, see the PDF standard, ISO 32000-1:2008, §9.10.3 ("ToUnicode CMaps").
        // This means that we don't treat the hex string as one Big Endian integer, and only
        // look at the last byte for the purposes of the range.
        let mut code_units: Vec<u16> = parts[2]
            .trim_matches(|c| c == '<' || c == '>')
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u16::from_str_radix(std::str::from_utf8(chunk).unwrap(), 16))
            .collect::<Result<_, _>>()
            .map_err(|_| PdfError::InvalidUtf8)?;

        let original_last = code_units.last().copied();
        for i in start_cid_u16..=end_cid_u16 {
            if let (Some(c), Some(orig)) = (code_units.last_mut(), original_last) {
                // Technically, this is supposed to be *byte* addition, so it's not
                // to-spec, but this is good enough.
                *c = orig.checked_add(i - start_cid_u16).ok_or_else(|| {
                    PdfError::EncodingError(format!(
                        "In CMap for {font_key}, ranged destination overflowed u16"
                    ))
                })?;
            }
            let unicode: String = char::decode_utf16(code_units.iter().copied())
                .map(|r| r.map_err(|e| PdfError::EncodingError(format!("Invalid UTF-16: {e}"))))
                .collect::<Result<_, _>>()?;
            if unicode == " " {
                *space_cid = Some(i64::from(i));
            }
            let key = if start_cid.len() == 2 && end_cid.len() == 2 {
                format!("{i:02x}")
            } else {
                format!("{i:04x}")
            };
            cmap.insert(key, unicode);

            if cmap.len() > MAX_CMAP_ENTRIES {
                return Err(PdfError::EncodingError(format!(
                    "CMap for {font_key} exceeds maximum allowed entries."
                )));
            }
        }
    }

    Ok(())
}

/// Parse all `begincodespacerange`..`endcodespacerange` blocks in a CMap.
///
/// Extracts `<lo>` `<hi>` hex pairs regardless of spacing or line breaks. Only one-byte (2 hex
/// digits) and two-byte (4 hex digits) ranges with matching widths and valid per-byte bounds
/// (`lo[k] <= hi[k]`) are kept; malformed or 3/4-byte entries are ignored. Rejects CMaps with
/// more than [`MAX_CODESPACE_RANGES`] range pairs.
fn parse_codespace_ranges(cmap: &str, font_key: &str) -> Result<Vec<CodespaceRange>, PdfError> {
    let mut ranges = Vec::new();
    let mut seen_pairs = 0;
    let mut pos = 0;

    while let Some(rel_start) = cmap[pos..].find("begincodespacerange") {
        let block_start = pos + rel_start + "begincodespacerange".len();
        let Some(rel_end) = cmap[block_start..].find("endcodespacerange") else {
            log::warn!("ToUnicode CMap has `begincodespacerange` without `endcodespacerange`");
            break;
        };
        let block = &cmap[block_start..block_start + rel_end];
        pos = block_start + rel_end + "endcodespacerange".len();

        let mut cursor = block;
        let mut next_hex_token = || -> Option<&str> {
            let open = cursor.find('<')?;
            let rest = &cursor[open + 1..];
            let close = rest.find('>')?;
            let token = rest[..close].trim();
            cursor = &rest[close + 1..];
            Some(token)
        };

        while let (Some(lo_hex), Some(hi_hex)) = (next_hex_token(), next_hex_token()) {
            seen_pairs += 1;
            if seen_pairs > MAX_CODESPACE_RANGES {
                return Err(PdfError::EncodingError(format!(
                    "CMap for {font_key} exceeds maximum allowed codespace ranges."
                )));
            }
            if lo_hex.len() != hi_hex.len() {
                log::warn!(
                    "Ignoring codespace range with mismatched widths: <{lo_hex}> <{hi_hex}>"
                );
                continue;
            }
            match lo_hex.len() {
                2 => {
                    if let (Ok(lo), Ok(hi)) = (
                        u8::from_str_radix(lo_hex, 16),
                        u8::from_str_radix(hi_hex, 16),
                    ) && lo <= hi
                    {
                        ranges.push(CodespaceRange::OneByte { lo, hi });
                    }
                }
                4 => {
                    if let (Ok(lo_val), Ok(hi_val)) = (
                        u16::from_str_radix(lo_hex, 16),
                        u16::from_str_radix(hi_hex, 16),
                    ) {
                        let lo = lo_val.to_be_bytes();
                        let hi = hi_val.to_be_bytes();
                        if lo[0] <= hi[0] && lo[1] <= hi[1] {
                            ranges.push(CodespaceRange::TwoByte { lo, hi });
                        }
                    }
                }
                _ => {
                    log::debug!(
                        "Ignoring unsupported {}-hex-digit codespace range <{lo_hex}> <{hi_hex}>",
                        lo_hex.len()
                    );
                }
            }
        }
    }

    Ok(ranges)
}

/// Parse a CMap string. A font key is taken as reference to provide more context in errors.
///
/// Currently, this CMap parser supports `begincodespacerange`..`endcodespacerange` plus multiple
/// `beginbfchar`..`endbfchar` and `beginbfrange`..`endbfrange` blocks, but does not support more
/// complex use cases such as those involving `begincidrange`..`endcidrange`. Note that per ISO
/// 32000-1:2008, Section 9.7.5.4(e), `beginrearrangedfont`..`endrearrangedfont` should not be used
/// in embedded CMaps; moreover, `usefont`s should only specify a font number of 0.
///
/// # Arguments
///
/// * `cmap` - The entirety of the CMap to parse.
/// * `font_key` - The key for the current font being parsed, used for logging.
///
/// # Returns
///
/// A [`ParsedCMap`] containing the CID-to-Unicode mappings, optional space char code, and any
/// parsed codespace ranges.
///
/// # Errors
///
/// * `PdfError::EncodingError` in the following cases:
///     * A block ends unexpectedly on "beginbf".
///     * A mapping in a `bfchar` block contains invalid UTF-16 code units.
///     * A `bfrange` block contains arrays (currently unsupported).
///     * A `bfrange` block contains an invalid UTF-16 CID.
///     * The range contains invalid UTF-8 characters.
///     * Any of the specified ranges in a `bfrange` block contains an end index that overflows,
///       disallowed by the spec.
///     * The CMap contains more than 8192 entries (heuristically chosen).
pub(crate) fn parse_cmap(cmap: &str, font_key: &str) -> Result<ParsedCMap, PdfError> {
    let mut mappings = HashMap::new();
    let mut space_cid = None;
    let codespace_ranges = parse_codespace_ranges(cmap, font_key)?;
    let bytes = cmap.as_bytes();

    let mut cmap_pos = 0;
    // The spec limits each mapping set to 100 lines, and requires any font needing more than that
    // many entries to split them into batches of at most 100, see Adobe Technical Notes #5014,
    // "Adobe CMap and CIDFont Files Specification", §7.4 ("Operator Details").
    while let Some(bf_pos) = cmap[cmap_pos..].find("beginbf") {
        let offset = "beginbf".len();
        let Some(&discriminant) = bytes.get(cmap_pos + bf_pos + offset) else {
            return Err(PdfError::EncodingError(format!(
                "CMap type for {font_key} could not be determined."
            )));
        };

        if discriminant == b'c' {
            // `beginbfchar`..`endbfchar` section
            let csrange_begin = cmap_pos + bf_pos + offset + "char".len();
            let csrange_end = csrange_begin
                + cmap[csrange_begin..]
                    .find("endbfchar")
                    .ok_or(PdfError::EncodingError(format!(
                        "Deflated ToUnicode CMap for font {font_key} has no `endbfchar`."
                    )))?;
            let csrange = cmap[csrange_begin..csrange_end].trim();
            parse_bfchar_block(csrange, font_key, &mut mappings, &mut space_cid)?;

            cmap_pos = csrange_end + "endbfchar".len();
        } else if discriminant == b'r' {
            // `beginbfrange`..`endbfrange` section
            let csrange_begin = cmap_pos + bf_pos + offset + "range".len();
            let csrange_end = csrange_begin
                + cmap[csrange_begin..]
                    .find("endbfrange")
                    .ok_or(PdfError::EncodingError(format!(
                        "Deflated ToUnicode CMap for font {font_key} has no `endbfrange`."
                    )))?;
            let csrange = cmap[csrange_begin..csrange_end].trim();
            parse_bfrange_block(csrange, font_key, &mut mappings, &mut space_cid)?;

            cmap_pos = csrange_end + "endbfrange".len();
        } else {
            return Err(PdfError::EncodingError(format!(
                "CMap type for {font_key} could not be determined."
            )));
        }
    }

    if mappings.is_empty() {
        return Err(PdfError::EncodingError(format!(
            "Font {font_key} contains an unrecognized CMap kind."
        )));
    }

    Ok(ParsedCMap {
        mappings,
        space_cid,
        codespace_ranges,
    })
}

/// Read and parse a font's `ToUnicode` CMap.
///
/// # Arguments
///
/// * `doc` - The PDF document containing the CMap.
/// * `to_unicode` - The font dictionary's `ToUnicode` entry.
/// * `font_key` - The font key, used to provide context in errors.
///
/// # Returns
///
/// The parsed [`ParsedCMap`] containing mappings, optional space code, and codespace ranges.
///
/// # Errors
///
/// * `PdfError::EncodingError` if the CMap cannot be read, decompressed, or parsed.
/// * `PdfError::InternalError` if the CMap reference does not point to a valid object.
/// * `PdfError::InvalidUtf8` if the decompressed CMap is not valid UTF-8.
fn read_to_unicode_cmap(
    doc: &Document,
    to_unicode: &Object,
    font_key: &str,
) -> Result<ParsedCMap, PdfError> {
    let cmap_ref = to_unicode.as_reference().map_err(|_| {
        PdfError::EncodingError(format!(
            "Font {font_key}'s ToUnicode CMap could not be read."
        ))
    })?;

    let decompressed = doc
        .get_object(cmap_ref)
        .map_err(|_| {
            PdfError::InternalError(format!(
                "Font {font_key}'s ToUnicode CMap points to invalid reference.",
            ))
        })?
        .as_stream()
        .map_err(|_| {
            PdfError::EncodingError(format!(
                "Font {font_key}'s ToUnicode CMap could not be read."
            ))
        })?
        .decompressed_content()
        .map_err(|_| {
            PdfError::EncodingError(format!(
                "Font {font_key}'s ToUnicode CMap could not be deflated."
            ))
        })?;

    let cmap = String::from_utf8(decompressed).map_err(|_| PdfError::InvalidUtf8)?;
    parse_cmap(&cmap, font_key)
}

/// Attempt to get the font encoding for a font key on a specific page.
///
/// This function uses the font subtype and encoding to distinguish simple fonts from CID-keyed
/// fonts. A `ToUnicode` CMap takes priority for Unicode extraction for either kind of font.
///
/// # Returns
///
/// The font encoding and any available `ToUnicode` mappings.
///
/// # Errors
///
/// * `PdfError::PageFontError` if getting page fonts failed.
/// * `PdfError::FontNotFound` if the font key does not exist.
/// * `PdfError::EncodingError` if the font dictionary:
///      * Has a ToUnicode CMap that could not be read or deflated.
///      * Has a ToUnicode CMap without a `beginbfchar`, `endbfchar`, `beginbfrange`, or
///        `endbfrange` marker.
/// * `PdfError::InternalError` if the font dictionary:
///      * Does not have a /Subtype that could be read.
///      * Has a /ToUnicode reference that is invalid.
/// * `PdfError::InvalidUtf8` if the deflated ToUnicode CMap is not valid UTF-8.
///
/// # Panics
///
/// * If any of the keys in the font dictionary are not valid UTF-8.
pub(crate) fn compute_font_encoding(
    doc: &Document,
    font_obj: &HashMap<&str, &Object>,
    font_key: &str,
) -> Result<FontEncoding, PdfError> {
    // Test 1: if the font has:
    //   /Subtype /Type1
    //   /Subtype /MMType1
    //   /Subtype /TrueType
    //   /Subtype /Type3
    // then it is a simple font. ISO 32000-1:2008, §9.10.2, "Mapping character codes to Unicode
    // values", gives a ToUnicode CMap priority over the font's Encoding when both are present.
    let font_subtype = str::from_utf8(
        font_obj
            .get("Subtype")
            .ok_or(PdfError::MissingSubtype)?
            .as_name()
            .map_err(|_| {
                PdfError::InternalError(format!(
                    "Expected font {font_key}'s Subtype key to be a `name`"
                ))
            })?,
    )
    .map_err(|e| {
        PdfError::InternalError(format!(
            "Font {font_key}'s Subtype value is not valid UTF-8: {e}"
        ))
    })?;

    if ["Type1", "MMType1", "TrueType", "Type3"].contains(&font_subtype) {
        let (mappings, space_code) = match font_obj.get("ToUnicode") {
            Some(to_unicode) => match read_to_unicode_cmap(doc, to_unicode, font_key) {
                Ok(parsed) => (Some(parsed.mappings), parsed.space_cid),
                Err(error) => {
                    log::warn!(
                        "Ignoring unusable ToUnicode CMap for simple font {font_key}: {error}"
                    );
                    (None, None)
                }
            },
            None => (None, None),
        };
        return Ok(FontEncoding::Simple {
            mappings,
            space_code,
        });
    }

    // Test 2: Type0 fonts are composite (CID-keyed) fonts. Decoding relies on their `ToUnicode`
    // CMap (supporting 1-byte, 2-byte, and mixed 1/2-byte codes via `begincodespacerange` or key
    // width fallback; predefined non-ToUnicode CMaps and 3/4-byte codes are not interpreted
    // directly). Also recognize Identity-H/V encodings when a non-standard subtype is used.
    let is_identity_encoding = font_obj
        .get("Encoding")
        .and_then(|enc| enc.as_name().ok())
        .is_some_and(|enc| matches!(enc, b"Identity-H" | b"Identity-V"));
    let is_cid_keyed = font_subtype == "Type0" || is_identity_encoding;

    if is_cid_keyed {
        let Some(to_unicode) = font_obj.get("ToUnicode") else {
            log::debug!(
                "CID-keyed font {font_key} does not have a ToUnicode CMap; text using it will be skipped."
            );
            return Ok(FontEncoding::Unmappable);
        };

        let parsed = read_to_unicode_cmap(doc, to_unicode, font_key)?;
        let code_width = CMapCodeWidth::resolve(
            &parsed.codespace_ranges,
            &parsed.mappings,
            is_identity_encoding,
        );

        Ok(FontEncoding::CIDKeyed {
            mappings: parsed.mappings,
            space_cid: parsed.space_cid,
            code_width,
        })
    } else {
        // If we got here, then we don't have a good idea; emit a warning and assume Simple.
        log::warn!(
            "No heuristic matched for font {font_key}; assuming simple. This is likely wrong."
        );
        Ok(FontEncoding::Simple {
            mappings: None,
            space_code: None,
        })
    }
}

/// Expand a CIDFont's `/W` array into a flat CID-to-width map.
///
/// Entries of the `/W` array are in one of two forms (see ISO 32000-2:2020 §9.7.4.3, "Glyph metrics
/// in CIDFonts"): `c [w1 w2 ... wn]`, where consecutive CIDs starting at `c` take the listed widths,
/// or `c_first c_last w`, where every CID in the inclusive range takes width `w`.
///
/// # Arguments
///
/// * `widths` - The `/W` array `Object` from the CIDFont dictionary.
///
/// # Returns
///
/// A map from CID to glyph width in text space units.
///
/// # Errors
///
/// * `PdfError::EncodingError` if `/W` is not an array, an entry head is not an integer CID, or a
///   range-form entry's width is not a number.
fn expand_cidfont_w(doc: &Document, widths: &Object) -> Result<HashMap<i64, f32>, PdfError> {
    let widths = if let Object::Reference(obj) = widths {
        doc.get_object(*obj).map_err(|e| {
            PdfError::EncodingError(format!("CIDFont /W specified an invalid reference: {e}"))
        })?
    } else {
        widths
    };

    let entries = widths
        .as_array()
        .map_err(|e| PdfError::EncodingError(format!("/W was not an array: {e}")))?;

    let mut map = HashMap::new();

    let mut i = 0;
    while i < entries.len() {
        let Ok(cid) = entries[i].as_i64() else {
            return Err(PdfError::EncodingError(format!(
                "Found value {:?} in /W, but expected an integer CID",
                entries[i]
            )));
        };

        match entries.get(i + 1) {
            Some(Object::Array(ws)) => {
                for (j, w) in ws.iter().enumerate() {
                    if let Ok(w) = w.as_float() {
                        map.insert(cid + j as i64, w);
                        if map.len() > MAX_CMAP_ENTRIES {
                            return Err(PdfError::EncodingError(format!(
                                "/W expands to more than {MAX_CMAP_ENTRIES} entries"
                            )));
                        }
                    }
                }
                i += 2;
            }
            Some(Object::Integer(end_cid)) => {
                let Some(w) = entries.get(i + 2).and_then(|o| o.as_float().ok()) else {
                    return Err(PdfError::EncodingError(format!(
                        "Found value {:?} in /W, but expected a width",
                        entries.get(i + 2)
                    )));
                };
                for cid in cid..=*end_cid {
                    map.insert(cid, w);
                    if map.len() > MAX_CMAP_ENTRIES {
                        return Err(PdfError::EncodingError(format!(
                            "/W expands to more than {MAX_CMAP_ENTRIES} entries"
                        )));
                    }
                }
                i += 3;
            }
            _ => i += 1,
        }
    }

    Ok(map)
}

/// Resolve a Type0 font's descendant CIDFont dictionary.
///
/// CID fonts attach their glyph metrics (`/W`, `/DW`) to the descendant CIDFont rather than the
/// Type0 parent dictionary. In PDF, a Type0 font has exactly one descendant, which is always a
/// CIDFont (multiple descendants are a PostScript-only feature; see ISO 32000-2:2020 §9.7.1,
/// "General").
///
/// # Arguments
///
/// * `doc` - The PDF document, used to resolve indirect references.
/// * `font_dict` - The page-level font dictionary (a Type0 font).
///
/// # Returns
///
/// The descendant CIDFont dictionary, or `None` if the font has no readable `/DescendantFonts`
/// entry.
fn get_descendant_cidfont<'a>(
    doc: &'a Document,
    font_dict: &HashMap<&str, &'a Object>,
) -> Option<&'a Dictionary> {
    let descendants = match *font_dict.get("DescendantFonts")? {
        Object::Array(arr) => arr,
        Object::Reference(r) => doc.get_object(*r).ok()?.as_array().ok()?,
        _ => return None,
    };

    let descendant = match descendants.first()? {
        Object::Reference(r) => doc.get_object(*r).ok()?,
        obj @ Object::Dictionary(_) => obj,
        _ => return None,
    };

    descendant.as_dict().ok()
}

/// Get the width of a space for a given font in text space units.
///
/// Text spacing operators specify widths in text-space units, so this is the unit most useful for
/// parsing purposes. This is particularly useful for computing word boundaries when the PDF
/// creation program uses kerning adjustments instead of emitting a space glyph. For example,
/// Computer Modern has aggressive kern pairs (e.g., "To", "Ta", "AV"), and `pdflatex` emits them as
/// positive `TJ` adjustments (see ISO 32000-2:2020 §9.4.4, "Text space details").
///
/// # Arguments
///
/// * `doc` - The document being parsed.
/// * `font_dict` - The font resource dictionary. For a Type0 (Composite) font, this is the root
///   Type0 font, not its descendant CIDFont.
/// * `font_key` - The font key, used for error messages.
/// * `font_encoding` - The font's encoding, see [`compute_font_encoding`].
///
/// # Returns
///
/// The width of the space glyph in the font, or [`DEFAULT_SPACE_WIDTH`] if it could not be computed.
pub(crate) fn get_space_width(
    doc: &Document,
    font_dict: &HashMap<&str, &Object>,
    font_key: &str,
    font_encoding: &FontEncoding,
) -> f32 {
    let first_char = font_dict
        .get("FirstChar")
        .and_then(|f| f.as_i64().ok())
        .unwrap_or(0_i64);

    match font_encoding {
        FontEncoding::Simple { space_code, .. } => {
            let space_code = space_code.unwrap_or(32);
            font_dict
                .get("Widths")
                .and_then(|w| w.as_array().ok())
                .and_then(|ws| {
                    space_code
                        .checked_sub(first_char)
                        .and_then(|index| usize::try_from(index).ok())
                        .and_then(|index| ws.get(index))
                })
                .and_then(|w| w.as_float().ok())
                .unwrap_or(DEFAULT_SPACE_WIDTH)
        }
        FontEncoding::CIDKeyed { space_cid, .. } => {
            // /W and /DW are defined using the CIDFont dictionary (ISO 32000-2:2020 §9.7.4.3);
            // the Type0 parent has no such entries.
            let cidfont = get_descendant_cidfont(doc, font_dict);

            let widths = cidfont
                .and_then(|d| d.get(b"W".as_ref()).ok())
                .and_then(|w| {
                    expand_cidfont_w(doc, w)
                        .map_err(|e| {
                            log::warn!("Font {font_key}: {e}; falling back to /DW.");
                            e
                        })
                        .ok()
                });

            widths
                .and_then(|map| space_cid.and_then(|cid| map.get(&cid).copied()))
                .unwrap_or(
                    cidfont
                        .and_then(|d| d.get(b"DW".as_ref()).ok())
                        .and_then(|obj| {
                            if let Object::Reference(dw) = obj {
                                doc.get_object(*dw).ok()
                            } else {
                                Some(obj)
                            }
                        })
                        .and_then(|v| v.as_float().ok())
                        .unwrap_or(DEFAULT_SPACE_WIDTH),
                )
        }
        FontEncoding::Unmappable => DEFAULT_SPACE_WIDTH,
    }
}

#[cfg(test)]
mod tests {
    use zqa_macros::test_eq;

    use super::*;

    #[test]
    fn test_iter_codepoints_decodes_pdf_literal_escapes() {
        let input = b"\\(A\\)\\\\\\n\\r\\t\\b\\f\\101\\12\\1x\\400\\777\\\r\nB";
        let decoded: Vec<u8> = IterCodepoints::new(input).collect();

        assert_eq!(
            decoded,
            vec![
                b'(', b'A', b')', b'\\', b'\n', b'\r', b'\t', 0x08, 0x0c, b'A', b'\n', 1, b'x', 0,
                255, b'B'
            ]
        );
    }

    #[test]
    fn test_parse_cmap_ranged() {
        // A range that walks from CID 000B to 000C, mapping the last code unit upward from
        // U+0028 ('('). So 000B -> '(' and 000C -> ')'.
        let cmap = "\
1 beginbfrange
<000b> <000c> <0028>
endbfrange";

        let ParsedCMap { mappings, .. } = parse_cmap(cmap, "F1").expect("ranged CMap should parse");

        assert_eq!(mappings.len(), 2);
        assert_eq!(mappings.get("000b"), Some(&"(".to_string()));
        assert_eq!(mappings.get("000c"), Some(&")".to_string()));
    }

    #[test]
    fn test_parse_cmap_ranged_multi_entry() {
        // Two ranges in a single block, with the start CID and Unicode code points not aligned.
        // The first range maps 0041..=0043 onto 'a'..='c'; the second maps a single CID 0050 to 'Z'.
        let cmap = "\
2 beginbfrange
<0041> <0043> <0061>
<0050> <0050> <005a>
endbfrange";

        let ParsedCMap { mappings, .. } = parse_cmap(cmap, "F2").expect("ranged CMap should parse");

        assert_eq!(mappings.len(), 4);
        assert_eq!(mappings.get("0041"), Some(&"a".to_string()));
        assert_eq!(mappings.get("0042"), Some(&"b".to_string()));
        assert_eq!(mappings.get("0043"), Some(&"c".to_string()));
        assert_eq!(mappings.get("0050"), Some(&"Z".to_string()));
    }

    #[test]
    fn test_parse_cmap_ranged_rejects_arrays() {
        // Array destinations in a `bfrange` are not yet supported and must surface an error
        // rather than silently dropping the line.
        let cmap = "\
1 beginbfrange
<0001> <0003> [<0041> <0042> <0043>]
endbfrange";

        let err = parse_cmap(cmap, "F3").expect_err("array ranges are unsupported");
        assert!(matches!(err, PdfError::EncodingError(_)));
    }

    #[test]
    fn test_parse_cmap_multiple_bfchar_blocks() {
        // The spec caps each block at 100 entries, so large CMaps split into multiple blocks;
        // mappings from every block must be collected, not just the first.
        let cmap = "\
1 beginbfchar
<0001> <0041>
endbfchar
1 beginbfchar
<0002> <0042>
endbfchar";

        let ParsedCMap { mappings, .. } =
            parse_cmap(cmap, "F5").expect("multi-block bfchar CMap should parse");

        test_eq!(mappings.len(), 2);
        test_eq!(mappings.get("0001"), Some(&"A".to_string()));
        test_eq!(mappings.get("0002"), Some(&"B".to_string()));
    }

    #[test]
    fn test_parse_cmap_multiple_bfrange_blocks() {
        // Same multi-block case for ranged mappings: entries from the second block must not be
        // dropped.
        let cmap = "\
1 beginbfrange
<0001> <0002> <0041>
endbfrange
1 beginbfrange
<0003> <0003> <005a>
endbfrange";

        let ParsedCMap { mappings, .. } =
            parse_cmap(cmap, "F6").expect("multi-block bfrange CMap should parse");

        test_eq!(mappings.len(), 3);
        test_eq!(mappings.get("0001"), Some(&"A".to_string()));
        test_eq!(mappings.get("0002"), Some(&"B".to_string()));
        test_eq!(mappings.get("0003"), Some(&"Z".to_string()));
    }

    #[test]
    fn test_parse_cmap_mixed_bfchar_and_bfrange_blocks() {
        // A CMap may contain both bfchar and bfrange blocks; mappings from both kinds must be
        // collected.
        let cmap = "\
2 begincodespacerange
<00><7F>
<8140> <FEFE>
endcodespacerange
1 beginbfchar
<0001> <0041>
endbfchar
1 beginbfrange
<0002> <0003> <0042>
endbfrange";

        let ParsedCMap {
            mappings,
            codespace_ranges,
            ..
        } = parse_cmap(cmap, "F7").expect("mixed-kind CMap should parse");

        test_eq!(mappings.len(), 3);
        test_eq!(mappings.get("0001"), Some(&"A".to_string()));
        test_eq!(mappings.get("0002"), Some(&"B".to_string()));
        test_eq!(mappings.get("0003"), Some(&"C".to_string()));
        test_eq!(
            codespace_ranges,
            vec![
                CodespaceRange::OneByte { lo: 0x00, hi: 0x7f },
                CodespaceRange::TwoByte {
                    lo: [0x81, 0x40],
                    hi: [0xfe, 0xfe],
                },
            ]
        );

        // Oversized begincodespacerange blocks must be rejected rather than stalling parsing.
        let mut oversized = String::from("1 begincodespacerange\n");
        for _ in 0..=MAX_CODESPACE_RANGES {
            oversized.push_str("<0000> <FFFF>\n");
        }
        oversized.push_str("endcodespacerange\n1 beginbfchar\n<0001> <0041>\nendbfchar");
        let err = parse_cmap(&oversized, "F7_oversized")
            .expect_err("oversized begincodespacerange should error");
        assert!(matches!(err, PdfError::EncodingError(_)));
    }

    #[test]
    fn test_parse_cmap_ranged_missing_end_marker() {
        // A `beginbfrange` without its matching `endbfrange` is an error.
        let cmap = "\
1 beginbfrange
<000b> <000c> <0028>";

        let err = parse_cmap(cmap, "F4").expect_err("missing endbfrange should error");
        assert!(matches!(err, PdfError::EncodingError(_)));
    }

    #[test]
    fn test_parse_cmap_records_space_cid() {
        // The space char code must be captured from both bfchar and bfrange blocks. Here the
        // bfrange maps 0001..=0002 onto U+0020..U+0021, so 0001 is the space.
        let cmap = "\
1 beginbfchar
<0003> <0020>
endbfchar";
        let ParsedCMap { space_cid, .. } =
            parse_cmap(cmap, "F8").expect("bfchar CMap should parse");
        test_eq!(space_cid, Some(3));

        let cmap = "\
1 beginbfrange
<0001> <0002> <0020>
endbfrange";
        let ParsedCMap { space_cid, .. } =
            parse_cmap(cmap, "F9").expect("bfrange CMap should parse");
        test_eq!(space_cid, Some(1));

        // No space mapping at all means no space CID.
        let cmap = "\
1 beginbfchar
<0001> <0041>
endbfchar";
        let ParsedCMap { space_cid, .. } =
            parse_cmap(cmap, "F10").expect("CMap without space should parse");
        test_eq!(space_cid, None);
    }

    #[test]
    fn test_expand_cidfont_w_array_form() {
        // Format `c [w1 w2 ... wn]`: consecutive CIDs starting at `c` take the listed widths.
        let widths = Object::Array(vec![
            Object::Integer(1),
            Object::Array(vec![
                Object::Integer(500),
                Object::Real(600.5),
                Object::Integer(250),
            ]),
        ]);

        let doc = &Document::new();
        let map = expand_cidfont_w(doc, &widths).expect("array-form /W should expand");

        test_eq!(map.len(), 3);
        test_eq!(map.get(&1), Some(&500.0));
        test_eq!(map.get(&2), Some(&600.5));
        test_eq!(map.get(&3), Some(&250.0));
    }

    #[test]
    fn test_expand_cidfont_w_range_form_inclusive() {
        // Format `c_first c_last w`: the range includes `c_last` (ISO 32000-2:2020, 9.7.4.3).
        let widths = Object::Array(vec![
            Object::Integer(3),
            Object::Integer(5),
            Object::Integer(250),
        ]);

        let doc = &Document::new();
        let map = expand_cidfont_w(doc, &widths).expect("range-form /W should expand");

        test_eq!(map.len(), 3);
        test_eq!(map.get(&3), Some(&250.0));
        test_eq!(map.get(&4), Some(&250.0));
        test_eq!(map.get(&5), Some(&250.0));
        assert!(!map.contains_key(&6));
    }

    #[test]
    fn test_expand_cidfont_w_mixed_forms() {
        // A /W array usually mixes both formats. CID 0 is a legitimate start CID and must not be
        // dropped, and the parser must resynchronize at each entry boundary.
        let widths = Object::Array(vec![
            Object::Integer(0),
            Object::Array(vec![Object::Integer(100), Object::Integer(200)]),
            Object::Integer(3),
            Object::Integer(5),
            Object::Real(250.0),
        ]);

        let doc = &Document::new();
        let map = expand_cidfont_w(doc, &widths).expect("mixed-form /W should expand");

        test_eq!(map.len(), 5);
        test_eq!(map.get(&0), Some(&100.0));
        test_eq!(map.get(&1), Some(&200.0));
        test_eq!(map.get(&3), Some(&250.0));
        test_eq!(map.get(&4), Some(&250.0));
        test_eq!(map.get(&5), Some(&250.0));
        assert!(!map.contains_key(&2));
    }

    #[test]
    fn test_expand_cidfont_w_rejects_non_array() {
        let doc = &Document::new();
        let err =
            expand_cidfont_w(doc, &Object::Integer(42)).expect_err("non-array /W should error");
        assert!(matches!(err, PdfError::EncodingError(_)));
    }

    #[test]
    fn test_expand_cidfont_w_rejects_non_integer_head() {
        // Entry heads must be integer CIDs; anything else is malformed and must error rather than
        // desynchronize the parse.
        let widths = Object::Array(vec![Object::Name(b"Foo".to_vec())]);

        let doc = &Document::new();
        let err = expand_cidfont_w(doc, &widths).expect_err("non-integer CID head should error");
        assert!(matches!(err, PdfError::EncodingError(_)));
    }

    /// Add a Type0 font object described by `font_entries`, plus a single descendant CIDFont
    /// object described by `cidfont_entries`, to `doc`, returning the Type0 font's object ID.
    fn add_type0_font(
        doc: &mut Document,
        font_entries: Vec<(&'static str, Object)>,
        cidfont_entries: Vec<(&'static str, Object)>,
    ) -> lopdf::ObjectId {
        let mut font_entries = font_entries;
        let cidfont_id = doc.add_object(Dictionary::from_iter(cidfont_entries));
        font_entries.push((
            "DescendantFonts",
            Object::Array(vec![Object::Reference(cidfont_id)]),
        ));
        doc.add_object(Dictionary::from_iter(font_entries))
    }

    /// Build the `&str`-keyed dictionary map for font object `font_id`, mirroring [`get_font`]'s
    /// output.
    fn font_dict_map(doc: &Document, font_id: lopdf::ObjectId) -> HashMap<&str, &Object> {
        doc.get_object(font_id)
            .and_then(Object::as_dict)
            .expect("font object should be a dictionary")
            .iter()
            .map(|(k, v)| {
                (
                    std::str::from_utf8(k).expect("font keys should be UTF-8"),
                    v,
                )
            })
            .collect()
    }

    #[test]
    fn test_space_width_from_descendant_cidfont_w() {
        // The /W lives on the descendant CIDFont, not the Type0 parent.
        let mut doc = Document::with_version("1.5");
        let font_id = add_type0_font(
            &mut doc,
            vec![("Subtype", Object::Name(b"Type0".to_vec()))],
            vec![(
                "W",
                Object::Array(vec![
                    Object::Integer(32),
                    Object::Array(vec![Object::Integer(250)]),
                ]),
            )],
        );
        let font_dict = font_dict_map(&doc, font_id);
        let encoding = FontEncoding::CIDKeyed {
            mappings: HashMap::new(),
            space_cid: Some(32),
            code_width: CMapCodeWidth::TwoByte,
        };

        let width = get_space_width(&doc, &font_dict, "F1", &encoding);
        test_eq!(Some(width), Some(250.0));
    }

    #[test]
    fn test_space_width_from_descendant_cidfont_dw() {
        // With no /W, the descendant's /DW is the fallback. A /DW on the Type0 parent has no
        // meaning and must not be consulted.
        let mut doc = Document::with_version("1.5");
        let font_id = add_type0_font(
            &mut doc,
            vec![
                ("Subtype", Object::Name(b"Type0".to_vec())),
                ("DW", Object::Integer(777)),
            ],
            vec![("DW", Object::Integer(600))],
        );
        let font_dict = font_dict_map(&doc, font_id);
        let encoding = FontEncoding::CIDKeyed {
            mappings: HashMap::new(),
            space_cid: Some(32),
            code_width: CMapCodeWidth::TwoByte,
        };

        let width = get_space_width(&doc, &font_dict, "F1", &encoding);
        test_eq!(Some(width), Some(600.0));
    }

    #[test]
    fn test_compute_font_encoding_type0_with_named_and_stream_cmaps() {
        struct Case<'a> {
            key: &'a str,
            encoding: Object,
            cmap: Option<&'a [u8]>,
            expected_width: Option<CMapCodeWidth>,
            expected_entries: &'a [(&'a str, &'a str)],
        }

        let mut doc = Document::with_version("1.5");
        let enc_stream_id = doc.add_object(lopdf::Stream::new(Dictionary::new(), Vec::new()));

        let cases = [
            Case {
                key: "F1",
                encoding: Object::Name(b"UniGB-UCS2-H".to_vec()),
                cmap: Some(b"2 beginbfchar\n<0001> <4e2d>\n<0002> <6587>\nendbfchar"),
                expected_width: Some(CMapCodeWidth::TwoByte),
                expected_entries: &[("0001", "\u{4e2d}"), ("0002", "\u{6587}")],
            },
            Case {
                key: "F2",
                encoding: Object::Reference(enc_stream_id),
                cmap: Some(b"1 beginbfrange\n<41> <42> <0041>\nendbfrange"),
                expected_width: Some(CMapCodeWidth::OneByte),
                expected_entries: &[("41", "A"), ("42", "B")],
            },
            Case {
                key: "F3",
                encoding: Object::Name(b"GBK-EUC-H".to_vec()),
                cmap: Some(b"2 beginbfchar\n<41> <0041>\n<b0a1> <554a>\nendbfchar"),
                expected_width: Some(CMapCodeWidth::Mixed),
                expected_entries: &[("41", "A"), ("b0a1", "\u{554a}")],
            },
            Case {
                key: "F4",
                encoding: Object::Name(b"GBK-EUC-H".to_vec()),
                cmap: Some(
                    b"2 begincodespacerange\n<00> <7F>\n<8140> <FEFE>\nendcodespacerange\n1 beginbfchar\n<b0a1> <554a>\nendbfchar",
                ),
                expected_width: Some(CMapCodeWidth::Codespace(CodespaceTable::from_ranges(&[
                    CodespaceRange::OneByte { lo: 0x00, hi: 0x7f },
                    CodespaceRange::TwoByte {
                        lo: [0x81, 0x40],
                        hi: [0xfe, 0xfe],
                    },
                ]))),
                expected_entries: &[("b0a1", "\u{554a}")],
            },
            Case {
                key: "F5",
                encoding: Object::Name(b"UniGB-UCS2-H".to_vec()),
                cmap: None,
                expected_width: None,
                expected_entries: &[],
            },
        ];

        for case in cases {
            let mut entries = vec![
                ("Type", Object::Name(b"Font".to_vec())),
                ("Subtype", Object::Name(b"Type0".to_vec())),
                ("Encoding", case.encoding),
            ];
            if let Some(cmap) = case.cmap {
                let cmap_id = doc.add_object(lopdf::Stream::new(Dictionary::new(), cmap.to_vec()));
                entries.push(("ToUnicode", Object::Reference(cmap_id)));
            }
            let font_id = doc.add_object(Dictionary::from_iter(entries));
            let dict = font_dict_map(&doc, font_id);
            let encoding = compute_font_encoding(&doc, &dict, case.key)
                .expect("Type0 font encoding computation should succeed");
            match (encoding, case.expected_width) {
                (
                    FontEncoding::CIDKeyed {
                        mappings,
                        code_width,
                        ..
                    },
                    Some(expected),
                ) => {
                    test_eq!(code_width, expected);
                    for &(k, v) in case.expected_entries {
                        test_eq!(mappings.get(k).map(String::as_str), Some(v));
                    }
                }
                (FontEncoding::Unmappable, None) => {}
                (other, expected) => {
                    panic!("Font {}: expected {expected:?}, got {other:?}", case.key)
                }
            }
        }
    }
}
