//! Read the elements of a generated SVG document by name, independent of the attribute order and
//! spelling of the serialization.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Each test crate uses a part of this module.
#![allow(dead_code)]

use quick_xml::events::{BytesStart, Event};
use std::collections::BTreeMap;

/// One element of an SVG document.
#[derive(Debug, Default)]
pub struct Element {
    /// Element name, such as `circle`.
    pub name: String,
    /// Index of the parent element in the list of [`elements`]; `None` for the root.
    pub parent: Option<usize>,
    /// Attributes by name, with their unescaped values.
    pub attributes: BTreeMap<String, String>,
    /// Markup inside the element as written: escaped text and child elements.
    pub markup: String,
}

impl Element {
    /// Return the numeric value of attribute `key`; the test fails when it is missing.
    pub fn number(&self, key: &str) -> f64 {
        let value = self
            .attributes
            .get(key)
            .unwrap_or_else(|| panic!("{} has no {key}", self.name));
        value
            .parse()
            .unwrap_or_else(|_| panic!("{} {key}={value:?} is not a number", self.name))
    }
}

/// Return all elements of `svg` in document order; the test fails on malformed XML.
pub fn elements(svg: &str) -> Vec<Element> {
    let element = |tag: &BytesStart<'_>, parent: Option<usize>| Element {
        name: String::from_utf8_lossy(tag.name().as_ref()).into_owned(),
        parent,
        attributes: tag
            .attributes()
            .map(|attribute| {
                let attribute = attribute.expect("well-formed attribute");
                (
                    String::from_utf8_lossy(attribute.key.as_ref()).into_owned(),
                    attribute
                        .unescape_value()
                        .expect("well-formed value")
                        .into_owned(),
                )
            })
            .collect(),
        markup: String::new(),
    };
    let mut reader = quick_xml::Reader::from_str(svg);
    let mut found: Vec<Element> = Vec::new();
    // Index in `found` and markup start of each open element.
    let mut open: Vec<(usize, usize)> = Vec::new();
    loop {
        let parent = open.last().map(|&(i, _)| i);
        match reader.read_event().expect("well-formed XML") {
            Event::Start(tag) => {
                found.push(element(&tag, parent));
                open.push((found.len() - 1, reader.buffer_position() as usize));
            }
            Event::Empty(tag) => found.push(element(&tag, parent)),
            Event::End(tag) => {
                let (i, start) = open.pop().expect("matching start tag");
                // The end tag `</name>` precedes the reader position.
                let end = reader.buffer_position() as usize - tag.name().as_ref().len() - 3;
                found[i].markup = svg[start..end].to_string();
            }
            Event::Eof => break,
            _ => {}
        }
    }
    found
}

/// Return the value of attribute `key` on element `index` of `elements` or on its nearest
/// ancestor that sets it, as SVG inherits presentation attributes such as `font-size`.
pub fn inherited<'e>(elements: &'e [Element], index: usize, key: &str) -> Option<&'e str> {
    let mut current = Some(index);
    while let Some(i) = current {
        if let Some(value) = elements[i].attributes.get(key) {
            return Some(value);
        }
        current = elements[i].parent;
    }
    None
}
