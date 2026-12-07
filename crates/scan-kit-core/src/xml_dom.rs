//! A small element tree for configuration XML.
//!
//! Comments and the XML declaration are dropped on parse. The writer emits a
//! declaration and preserves attribute order.

#[derive(Clone, Debug, PartialEq)]
pub struct Elem {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub text: String,
    pub children: Vec<Elem>,
}

impl Elem {
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    pub fn set_attr(&mut self, name: &str, value: &str) {
        if let Some((_, slot)) = self.attrs.iter_mut().find(|(key, _)| key == name) {
            *slot = value.to_owned();
        } else {
            self.attrs.push((name.to_owned(), value.to_owned()));
        }
    }

    pub fn child(&self, name: &str) -> Option<&Elem> {
        self.children.iter().find(|child| child.name == name)
    }

    pub fn at_mut(&mut self, path: &[usize]) -> Option<&mut Elem> {
        let mut node = self;
        for index in path {
            node = node.children.get_mut(*index)?;
        }
        Some(node)
    }
}

pub fn parse_xml(input: &str) -> Result<Elem, String> {
    // A UTF-8 BOM is not markup; without this the parser errors on a file
    // an editor saved with one.
    let input = input.trim_start_matches('\u{feff}');
    let mut parser = Parser {
        bytes: input.as_bytes(),
        index: 0,
        depth: 0,
    };
    parser.skip_misc()?;
    if parser.done() {
        return Err("XML document is empty.".into());
    }
    let root = parser.element()?;
    parser.skip_misc()?;
    if !parser.done() {
        return Err("XML document has trailing content.".into());
    }
    Ok(root)
}

pub fn write_xml(root: &Elem) -> String {
    let mut out = String::from("<?xml version='1.0' encoding='utf-8'?>\n");
    write_elem(&mut out, root);
    out.push('\n');
    out
}

fn write_elem(out: &mut String, elem: &Elem) {
    out.push('<');
    out.push_str(&elem.name);
    for (key, value) in &elem.attrs {
        out.push(' ');
        out.push_str(key);
        out.push_str("=\"");
        out.push_str(&escape_attr(value));
        out.push('"');
    }
    // ponytail: the DOM keeps one text field plus children, so mixed
    // content (text interleaved with elements) loses its original order —
    // parse keeps both, write emits the text first. Ceiling: any config
    // file with real mixed content round-trips reordered. Upgrade path is
    // a Node enum recording positions, a bigger DOM change than a config
    // writer needs.
    let text = elem.text.trim();
    if elem.children.is_empty() && text.is_empty() {
        out.push_str("/>");
        return;
    }
    out.push('>');
    if !text.is_empty() {
        out.push_str(&escape_text(text));
    }
    for child in &elem.children {
        write_elem(out, child);
    }
    out.push_str("</");
    out.push_str(&elem.name);
    out.push('>');
}

fn escape_text(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            // A literal CR is normalized to LF by conformant readers (XML
            // 2.11) — only the reference form survives the trip.
            '\r' => out.push_str("&#13;"),
            _ => out.push(ch),
        }
    }
    out
}

fn escape_attr(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '"' => out.push_str("&quot;"),
            // Conformant readers normalize each literal whitespace byte in
            // an attribute value to a space (XML 3.3.3) — the reference
            // forms are exempt, so a tab or newline survives as itself for
            // every reader, not just this one.
            '\t' => out.push_str("&#9;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Device configs are a few levels deep; nesting past this is corruption or
/// hostility, and unbounded recursion here overflows the stack — an abort, not
/// a catchable error.
const MAX_DEPTH: usize = 256;

struct Parser<'a> {
    bytes: &'a [u8],
    index: usize,
    depth: usize,
}

impl Parser<'_> {
    fn done(&self) -> bool {
        self.index >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }

    /// `first` is already consumed. Bytes at or above 0x80 are a UTF-8 sequence,
    /// not a Latin-1 character. Casting each byte to `char` corrupts the text.
    fn push_utf8(&mut self, first: u8, out: &mut String) -> Result<(), String> {
        if first < 0x80 {
            out.push(first as char);
            return Ok(());
        }
        let width = match first {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => return Err("invalid UTF-8 in XML".into()),
        };
        let mut buf = [0u8; 4];
        buf[0] = first;
        for slot in 1..width {
            let next = self.bump()?;
            if !(0x80..0xC0).contains(&next) {
                return Err("invalid UTF-8 in XML".into());
            }
            buf[slot] = next;
        }
        let text = std::str::from_utf8(&buf[..width]).map_err(|_| "invalid UTF-8 in XML")?;
        out.push_str(text);
        Ok(())
    }

    fn bump(&mut self) -> Result<u8, String> {
        let byte = self
            .peek()
            .ok_or_else(|| "unexpected end of XML".to_owned())?;
        self.index += 1;
        Ok(byte)
    }

    fn skip_misc(&mut self) -> Result<(), String> {
        loop {
            self.skip_ws();
            if self.starts_with(b"<?") {
                self.skip_until(b"?>")?;
                continue;
            }
            if self.starts_with(b"<!--") {
                self.skip_until(b"-->")?;
                continue;
            }
            if self.starts_with(b"<!DOCTYPE") || self.starts_with(b"<![CDATA[") {
                return Err("unsupported XML declaration".into());
            }
            break;
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.index += 1;
        }
    }

    fn starts_with(&self, needle: &[u8]) -> bool {
        self.bytes[self.index..].starts_with(needle)
    }

    fn skip_until(&mut self, needle: &[u8]) -> Result<(), String> {
        if let Some(found) = self.bytes[self.index..]
            .windows(needle.len())
            .position(|window| window == needle)
        {
            self.index += found + needle.len();
            Ok(())
        } else {
            Err("unterminated XML markup".into())
        }
    }

    fn element(&mut self) -> Result<Elem, String> {
        self.expect(b'<')?;
        if matches!(self.peek(), Some(b'/' | b'!' | b'?')) {
            return Err("expected an XML element".into());
        }
        let name = self.name()?;
        let mut attrs: Vec<(String, String)> = Vec::new();
        // A linear find per attribute is O(n²) — crafted XML with thousands of
        // attributes on one element is a CPU bomb. Index the seen names.
        let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'/') => {
                    self.bump()?;
                    self.expect(b'>')?;
                    return Ok(Elem {
                        name,
                        attrs,
                        text: String::new(),
                        children: Vec::new(),
                    });
                }
                Some(b'>') => {
                    self.bump()?;
                    break;
                }
                Some(_) => {
                    let key = self.name()?;
                    self.skip_ws();
                    self.expect(b'=')?;
                    self.skip_ws();
                    let value = self.quoted()?;
                    if let Some(&slot) = seen.get(&key) {
                        attrs[slot].1 = value;
                    } else {
                        seen.insert(key.clone(), attrs.len());
                        attrs.push((key, value));
                    }
                }
                None => return Err("unterminated XML start tag".into()),
            }
        }
        let mut text = String::new();
        let mut children = Vec::new();
        loop {
            if self.peek().is_none() {
                return Err(format!("unterminated XML element <{name}>"));
            }
            if self.starts_with(b"</") {
                self.index += 2;
                let end = self.name()?;
                self.skip_ws();
                self.expect(b'>')?;
                if end != name {
                    return Err(format!("expected </{name}>, found </{end}>"));
                }
                break;
            }
            if self.starts_with(b"<!--") {
                self.skip_until(b"-->")?;
                continue;
            }
            if self.starts_with(b"<?") {
                self.skip_until(b"?>")?;
                continue;
            }
            if self.starts_with(b"<![CDATA[") {
                self.index += b"<![CDATA[".len();
                let start = self.index;
                self.skip_until(b"]]>")?;
                let end = self.index - b"]]>".len();
                text.push_str(
                    std::str::from_utf8(&self.bytes[start..end]).map_err(|err| err.to_string())?,
                );
                continue;
            }
            if self.peek() == Some(b'<') {
                self.depth += 1;
                if self.depth > MAX_DEPTH {
                    return Err("XML is nested too deeply".into());
                }
                children.push(self.element()?);
                self.depth -= 1;
                continue;
            }
            text.push_str(&self.text_run()?);
        }
        Ok(Elem {
            name,
            attrs,
            text,
            children,
        })
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        let found = self.bump()?;
        if found != byte {
            return Err(format!(
                "expected '{}', found '{}'",
                byte as char, found as char
            ));
        }
        Ok(())
    }

    fn name(&mut self) -> Result<String, String> {
        let start = self.index;
        while matches!(
            self.peek(),
            Some(b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b':' | b'-' | b'.')
        ) {
            self.index += 1;
        }
        if start == self.index {
            return Err("expected an XML name".into());
        }
        std::str::from_utf8(&self.bytes[start..self.index])
            .map(|name| name.to_owned())
            .map_err(|err| err.to_string())
    }

    fn quoted(&mut self) -> Result<String, String> {
        let quote = self.bump()?;
        if quote != b'"' && quote != b'\'' {
            return Err("expected a quoted XML attribute".into());
        }
        let mut out = String::new();
        loop {
            let byte = self.bump()?;
            if byte == quote {
                return Ok(out);
            }
            if byte == b'&' {
                out.push(self.entity()?);
                continue;
            }
            self.push_utf8(byte, &mut out)?;
        }
    }

    fn text_run(&mut self) -> Result<String, String> {
        let mut out = String::new();
        while let Some(byte) = self.peek() {
            if byte == b'<' {
                break;
            }
            self.bump()?;
            if byte == b'&' {
                out.push(self.entity()?);
            } else {
                self.push_utf8(byte, &mut out)?;
            }
        }
        Ok(out)
    }

    fn entity(&mut self) -> Result<char, String> {
        let start = self.index;
        while self.peek().is_some_and(|byte| byte != b';') {
            self.index += 1;
            if self.index - start > 16 {
                return Err("unterminated XML entity".into());
            }
        }
        self.expect(b';')?;
        let name = std::str::from_utf8(&self.bytes[start..self.index - 1])
            .map_err(|err| err.to_string())?;
        match name {
            "amp" => Ok('&'),
            "lt" => Ok('<'),
            "gt" => Ok('>'),
            "quot" => Ok('"'),
            "apos" => Ok('\''),
            _ if name.starts_with('#') => decode_numeric(name),
            _ => Err(format!("unknown XML entity &{name};")),
        }
    }
}

fn decode_numeric(name: &str) -> Result<char, String> {
    let digits = name.as_bytes();
    let value = if digits.get(1) == Some(&b'x') || digits.get(1) == Some(&b'X') {
        u32::from_str_radix(name.get(2..).unwrap_or(""), 16)
    } else {
        name.get(1..).unwrap_or("").parse::<u32>()
    };
    // Legal XML chars only: C0 controls (bar \t\n\r) would round-trip
    // into output the writer cannot legally encode.
    value
        .ok()
        .and_then(char::from_u32)
        .filter(|ch| (*ch as u32) >= 0x20 || matches!(ch, '\t' | '\n' | '\r'))
        .ok_or_else(|| format!("bad XML character reference &{name};"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_utf8_bom_is_stripped_before_parsing() {
        let root = parse_xml("\u{feff}<root/>").unwrap();
        assert_eq!(root.name, "root");
    }

    #[test]
    fn a_control_char_reference_is_rejected() {
        // a control char is not legal XML — the writer could not emit it back.
        assert!(parse_xml("<r>a&#8;b</r>").is_err());
        assert!(parse_xml("<r>a&#9;b</r>").is_ok());
        assert!(parse_xml("<r>a&#x1F600;</r>").is_ok());
    }

    // [req:SK-SFTW-045]
    #[test]
    fn attributes_keep_document_order_and_round_trip() {
        let xml = r#"<?xml version="1.0"?><root a="1" b="&amp;"><child c='x'/></root>"#;
        let root = parse_xml(xml).unwrap();
        assert_eq!(
            root.attrs,
            vec![("a".into(), "1".into()), ("b".into(), "&".into())]
        );
        assert_eq!(root.children[0].attr("c"), Some("x"));
        let again = parse_xml(&write_xml(&root)).unwrap();
        assert_eq!(again.attr("b"), Some("&"));
        assert_eq!(again.children[0].attr("c"), Some("x"));
    }

    #[test]
    fn non_ascii_text_and_attributes_round_trip() {
        let xml = "<device name=\"café\">µSv</device>";
        let root = parse_xml(xml).unwrap();
        assert_eq!(root.attr("name"), Some("café"));
        assert_eq!(root.text.trim(), "µSv");
        let again = parse_xml(&write_xml(&root)).unwrap();
        assert_eq!(again.attr("name"), Some("café"));
        assert_eq!(again.text.trim(), "µSv");
    }

    #[test]
    fn attribute_whitespace_round_trips_as_references() {
        let mut root = parse_xml("<root/>").unwrap();
        root.set_attr("note", "a\tb\nc\rd");
        let written = write_xml(&root);
        // Literal whitespace in an attribute is normalized away by
        // conformant readers — the output must carry references instead.
        assert!(written.contains("a&#9;b&#10;c&#13;d"), "{written}");
        let again = parse_xml(&written).unwrap();
        assert_eq!(again.attr("note"), Some("a\tb\nc\rd"));
    }

    #[test]
    fn a_literal_cr_in_text_writes_as_a_reference() {
        let mut root = parse_xml("<root/>").unwrap();
        root.text = "x\ry".into();
        let written = write_xml(&root);
        assert!(written.contains("x&#13;y"), "{written}");
        assert_eq!(parse_xml(&written).unwrap().text.trim(), "x\ry");
    }

    #[test]
    fn a_broken_tag_is_rejected() {
        assert!(parse_xml("<unclosed>").is_err());
    }

    #[test]
    fn deep_nesting_errors_instead_of_blowing_the_stack() {
        let deep = format!("{}oops{}", "<a>".repeat(300), "</a>".repeat(300));
        assert!(parse_xml(&deep).unwrap_err().contains("deeply"));
        let flat = format!("<root>{}</root>", "<a/>".repeat(3000));
        assert!(parse_xml(&flat).is_ok());
    }

    #[test]
    fn a_duplicate_attribute_keeps_the_last_value() {
        let elem = parse_xml("<e a=\"1\" a=\"2\"/>").unwrap();
        assert_eq!(elem.attr("a"), Some("2"));
        let out = write_xml(&elem);
        assert_eq!(out.matches("a=").count(), 1);
    }
}
