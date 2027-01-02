use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::fonts::FontSizeMarker;

#[derive(Clone, Debug)]
pub(crate) enum EditType {
    Insert(String),
    Replace(String),
}

#[derive(Clone, Debug)]
pub(crate) struct Edit {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) r#type: EditType,
}

impl PartialEq for Edit {
    fn eq(&self, other: &Self) -> bool {
        self.start == other.start && self.end == other.end
    }
}

impl Eq for Edit {}

impl PartialOrd for Edit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Edit {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.start < other.start {
            return Ordering::Greater;
        }

        if self.start > other.start {
            return Ordering::Less;
        }

        other.end.cmp(&self.end)
    }
}

#[allow(clippy::cast_sign_loss)]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn apply_edits(edits: &[Edit], input: &mut String, update_idx: &mut [FontSizeMarker]) {
    let sorted_edits = edits.iter().collect::<BTreeSet<_>>();

    if update_idx.is_empty() {
        for edit in &sorted_edits {
            match &edit.r#type {
                EditType::Insert(ins) => input.insert_str(edit.start, ins),
                EditType::Replace(new) => input.replace_range(edit.start..edit.end, new),
            }
        }
        return;
    }

    let mut updates = vec![0_i64; update_idx.len()];

    for edit in &sorted_edits {
        match &edit.r#type {
            EditType::Insert(ins) => {
                input.insert_str(edit.start, ins);
                let change_start_idx = update_idx.partition_point(|f| f.byte_index < edit.start);
                let delta = ins.len() as i64;
                for val in &mut updates[change_start_idx..] {
                    *val += delta;
                }
            }
            EditType::Replace(new) => {
                input.replace_range(edit.start..edit.end, new);
                // Markers at `edit.start` stay at the start of the replacement, markers strictly
                // inside `edit.start..edit.end` clamp to `edit.start`, and markers at or after
                // `edit.end` shift by the length delta.
                let after_start_idx = update_idx.partition_point(|f| f.byte_index < edit.end);
                let inside_start_idx = update_idx
                    .partition_point(|f| f.byte_index <= edit.start)
                    .min(after_start_idx);
                for (orig, val) in update_idx[inside_start_idx..after_start_idx]
                    .iter()
                    .zip(&mut updates[inside_start_idx..after_start_idx])
                {
                    *val += edit.start as i64 - orig.byte_index as i64;
                }
                let delta = new.len() as i64 - (edit.end as i64 - edit.start as i64);
                for val in &mut updates[after_start_idx..] {
                    *val += delta;
                }
            }
        }
    }

    for (orig, update) in update_idx.iter_mut().zip(updates) {
        orig.byte_index = (orig.byte_index as i64 + update) as usize;
    }
}

#[cfg(test)]
mod tests {
    use ordered_float::OrderedFloat;

    use super::*;

    fn marker(byte_index: usize) -> FontSizeMarker {
        FontSizeMarker {
            page_number: 0,
            byte_index,
            font_size: OrderedFloat(10.0),
            font_name: "CMR10".to_string(),
        }
    }

    #[test]
    fn test_apply_edits_shifts_all_markers_at_same_byte_index() {
        let mut text = "abcdef".to_string();
        let mut markers = vec![marker(0), marker(2), marker(2), marker(2), marker(4)];
        let edits = vec![Edit {
            start: 2,
            end: 4,
            r#type: EditType::Insert("^{".to_string()),
        }];

        apply_edits(&edits, &mut text, &mut markers);

        assert_eq!(text, "ab^{cdef");
        let indices: Vec<usize> = markers.iter().map(|m| m.byte_index).collect();
        assert_eq!(indices, vec![0, 4, 4, 4, 6]);

        // Shorter replacements must leave markers at `edit.start` untouched (not underflow),
        // clamp markers strictly inside the replaced span to `edit.start`, and shift all markers
        // at or after `edit.end`.
        let mut text = r"\000cd".to_string();
        let mut markers = vec![marker(0), marker(0), marker(2), marker(4), marker(4)];
        let edits = vec![Edit {
            start: 0,
            end: 4,
            r#type: EditType::Replace("-".to_string()),
        }];

        apply_edits(&edits, &mut text, &mut markers);

        assert_eq!(text, "-cd");
        let indices: Vec<usize> = markers.iter().map(|m| m.byte_index).collect();
        assert_eq!(indices, vec![0, 0, 0, 1, 1]);
    }
}
