//! Completion of slash commands and PDF references in the chat composer.

use std::ops::Range;
use std::path::Path;

use gpui_kit::assets::IconName;
use gpui_kit::base::input::{Enter, Escape, IndentInline, MoveDown, MoveUp};
use gpui_kit::component::input::TextareaState;
use gpui_kit::component::{ActiveTheme as _, Icon, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{
    Context, Div, MouseButton, ScrollHandle, SharedString, Task, TestSupportExt as _, Window, div,
    px, relative, rems,
};
use nucleo_matcher::Matcher;
use nucleo_matcher::pattern::{Atom, AtomKind, CaseMatching, Normalization};
use zqa::cli::placeholder::{
    SLASH_COMMANDS, format_mention_completion, get_active_mention, pdf_filenames,
};

use super::ZqaApp;

/// The query ends at the caret, but accepting it replaces the rest of the word too.
struct Trigger<'a> {
    query: &'a str,
    range: Range<usize>,
    force_quotes: bool,
}

impl<'a> Trigger<'a> {
    /// Locate the command or PDF mention being edited.
    ///
    /// # Arguments
    ///
    /// * `text` - The full draft.
    /// * `caret` - The caret's UTF-8 byte offset in `text`.
    ///
    /// # Returns
    ///
    /// The query up to the caret and the range it can replace, or `None` outside a completion.
    fn at(text: &'a str, caret: usize) -> Option<Self> {
        let suffix = text.get(caret..)?;
        let word_end = caret + suffix.find(char::is_whitespace).unwrap_or(suffix.len());

        if let Some(mention) = get_active_mention(text, caret) {
            // An opening quote in a later phrase or mention cannot close this filename.
            let end = if mention.force_quotes
                && let Some((tail, _)) = suffix.split_once('"')
                && !tail.contains(['\n', '\r'])
                && !tail.ends_with(char::is_whitespace)
                && !tail.split_whitespace().any(|word| word.starts_with('@'))
            {
                caret + tail.len() + 1
            } else {
                word_end
            };

            return Some(Self {
                query: mention.query,
                range: mention.start..end,
                force_quotes: mention.force_quotes,
            });
        }

        let query = &text[..caret];
        if !query.starts_with('/') || query.contains(['\n', '\r', '\t']) {
            return None;
        }

        // A space inside a subcommand is still part of the name. A space after
        // a complete command starts its arguments, which should not be matched.
        if query.contains(' ')
            && SLASH_COMMANDS.iter().any(|(name, _)| {
                query
                    .strip_prefix(*name)
                    .is_some_and(|rest| rest.starts_with(' '))
            })
        {
            return None;
        }

        Some(Self {
            query,
            range: 0..word_end,
            force_quotes: false,
        })
    }
}

#[derive(Clone)]
struct Item {
    label: SharedString,
    description: Option<&'static str>,
}

impl AsRef<str> for Item {
    fn as_ref(&self) -> &str {
        &self.label
    }
}

impl Item {
    /// When correcting the first word of `/doc list`, replace `list` too. Leave arguments
    /// alone, even if they happen to be subcommands of a different command.
    fn command_end(&self, text: &str, word_end: usize) -> usize {
        let Some((group, _)) = self.label.split_once(' ') else {
            return word_end;
        };
        if text[..word_end].contains(' ') {
            return word_end;
        }

        let suffix = text[word_end..].trim_start_matches(' ');
        let len = suffix.find(char::is_whitespace).unwrap_or(suffix.len());
        let next = &suffix[..len];

        if SLASH_COMMANDS
            .iter()
            .any(|(name, _)| name.split_once(' ') == Some((group, next)))
        {
            text.len() - suffix.len() + len
        } else {
            word_end
        }
    }

    /// Command names can include spaces, but only filenames need quotes.
    fn replacement(&self, force_quotes: bool) -> String {
        if self.description.is_some() {
            self.label.to_string()
        } else {
            format_mention_completion(&self.label, force_quotes)
        }
    }
}

/// A menu owns its directory lookup, so dismissing it also cancels the pending update.
pub(super) struct Suggestions {
    items: Vec<Item>,
    matches: Vec<Item>,
    matcher: Matcher,
    selected: usize,
    /// Enter accepts an explicit choice, even if the user navigated back to row zero.
    navigated: bool,
    scroll: ScrollHandle,
    caret: usize,
    range: Range<usize>,
    force_quotes: bool,
    empty_message: &'static str,
    lookup: Option<Task<()>>,
}

impl Suggestions {
    fn new(trigger: &Trigger<'_>, cx: &mut Context<ZqaApp>) -> Self {
        let mut menu = Self {
            items: Vec::new(),
            matches: Vec::new(),
            matcher: Matcher::default(),
            selected: 0,
            navigated: false,
            scroll: ScrollHandle::new(),
            caret: 0,
            range: trigger.range.clone(),
            force_quotes: trigger.force_quotes,
            empty_message: "No matching commands",
            lookup: None,
        };

        if trigger.range.start == 0 {
            menu.items = SLASH_COMMANDS
                .iter()
                .map(|&(name, description)| Item {
                    label: name.into(),
                    description: Some(description),
                })
                .collect();
        } else {
            menu.empty_message = "Looking for PDFs...";
            let files = cx.background_spawn(async { pdf_filenames(Path::new(".")) });
            menu.lookup = Some(cx.spawn(async move |app, cx| {
                let files = files.await;
                let _ = app.update(cx, |app, cx| {
                    app.show_pdf_names(files, cx);
                });
            }));
        }

        menu
    }

    /// Check whether the current selection invalidates the menu's query.
    ///
    /// # Arguments
    ///
    /// * `input` - The composer after a selection change.
    ///
    /// # Returns
    ///
    /// `true` if the caret moved or the user selected text.
    pub(super) fn caret_moved(&self, input: &TextareaState) -> bool {
        self.caret != input.cursor() || !input.selected_range().is_empty()
    }

    /// Rank literal, ordered subsequences. Characters such as `!` and `$` in filenames
    /// must not turn into search operators.
    fn filter(&mut self, trigger: Trigger<'_>, caret: usize) {
        let atom = Atom::new(
            trigger.query,
            CaseMatching::Ignore,
            Normalization::Smart,
            AtomKind::Fuzzy,
            false,
        );

        // Bound the number of GPUI rows in a directory with many PDFs.
        self.matches = atom
            .match_list(&self.items, &mut self.matcher)
            .into_iter()
            .take(50)
            .map(|(item, _)| item.clone())
            .collect();
        self.caret = caret;
        self.range = trigger.range;
        self.force_quotes = trigger.force_quotes;
        self.selected = 0;
        self.navigated = false;
        self.scroll.scroll_to_item(0);
    }

    /// Plain Enter submits a complete draft unless the user picked a suggestion.
    /// Modified Enter keeps the textarea's usual behavior.
    pub(super) fn attach(&self, card: Div, cx: &mut Context<ZqaApp>) -> Div {
        card.capture_action(cx.listener(|app, _: &Escape, _, cx| {
            cx.stop_propagation();
            app.dismiss_suggestions(cx);
        }))
        .when(!self.matches.is_empty(), |card| {
            card.capture_action(cx.listener(|app, _: &MoveUp, _, cx| {
                app.move_suggestion(-1, cx);
            }))
            .capture_action(cx.listener(|app, _: &MoveDown, _, cx| {
                app.move_suggestion(1, cx);
            }))
            .capture_action(cx.listener(|app, _: &IndentInline, window, cx| {
                app.accept_suggestion(window, cx);
            }))
            .capture_action(cx.listener(|app, enter: &Enter, window, cx| {
                if !enter.shift && !enter.secondary {
                    app.accept_suggestion_on_enter(window, cx);
                }
            }))
        })
        .child(
            v_flex()
                .id("suggestions")
                .test_support()
                .absolute()
                .bottom(relative(1.))
                .left_0()
                .right_0()
                .mb_2()
                .rounded_xl()
                .shadow_lg()
                .border_1()
                .border_color(cx.theme().border)
                .bg(cx.theme().popover)
                .text_color(cx.theme().popover_foreground)
                .text_size(px(13.))
                .p_1()
                .occlude()
                .on_mouse_down_out(cx.listener(|app, _, _, cx| app.dismiss_suggestions(cx)))
                .when(self.matches.is_empty(), |popup| {
                    popup.child(
                        div()
                            .px_3()
                            .py_2()
                            .text_color(cx.theme().muted_foreground)
                            .child(self.empty_message),
                    )
                })
                .when(!self.matches.is_empty(), |popup| {
                    popup.child(
                        div()
                            .id("suggestion-list")
                            .max_h(px(204.))
                            .overflow_y_scroll()
                            .track_scroll(&self.scroll)
                            .children(
                                self.matches
                                    .iter()
                                    .enumerate()
                                    .map(|(i, item)| self.row(i, item, cx)),
                            ),
                    )
                }),
        )
    }

    fn row(&self, index: usize, item: &Item, cx: &mut Context<ZqaApp>) -> impl IntoElement + use<> {
        h_flex()
            .id(("suggestion", index))
            .test_support()
            .h(px(34.))
            .px_2()
            .gap_2()
            .rounded_lg()
            .cursor_pointer()
            .when(index == self.selected, |row| {
                row.bg(cx.theme().primary.opacity(0.13))
            })
            .hover(|row| row.bg(cx.theme().secondary_hover))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |app, _, window, cx| {
                    window.prevent_default();

                    if let Some(menu) = &mut app.suggestions {
                        menu.selected = index;
                        app.accept_suggestion(window, cx);
                    }
                }),
            )
            .when_some(item.description, |row, description| {
                row.child(
                    div()
                        .w(rems(8.))
                        .flex_shrink_0()
                        .font_family(cx.theme().mono_font_family.clone())
                        .child(item.label.clone()),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_color(cx.theme().muted_foreground)
                        .child(description),
                )
            })
            .when(item.description.is_none(), |row| {
                row.child(Icon::new(IconName::FileText).xsmall()).child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .child(item.label.clone()),
                )
            })
            .when(index == self.selected, |row| {
                row.child(
                    div()
                        .text_size(px(11.))
                        .text_color(cx.theme().muted_foreground)
                        .child("Tab"),
                )
            })
    }
}

impl ZqaApp {
    /// A completed lookup belongs to the open mention. Filtering uses the latest input,
    /// not the fragment that was present when the lookup began.
    pub(super) fn show_pdf_names(
        &mut self,
        files: std::io::Result<Vec<String>>,
        cx: &mut Context<Self>,
    ) {
        let Some(menu) = &mut self.suggestions else {
            return;
        };

        match files {
            Ok(names) => {
                menu.empty_message = if names.is_empty() {
                    "No PDFs in the current directory"
                } else {
                    "No matching PDFs"
                };
                menu.items = names
                    .into_iter()
                    .map(|name| Item {
                        label: name.into(),
                        description: None,
                    })
                    .collect();
            }
            Err(_) => menu.empty_message = "Could not read the current directory",
        }

        self.refresh_suggestions(cx);
    }

    /// Match against the live caret, including edits made while the directory was loading.
    pub(super) fn refresh_suggestions(&mut self, cx: &mut Context<Self>) {
        let input = self.input_state.read(cx);
        let caret = input.cursor();
        let text = input.value();

        if self.phase.accepts_commands()
            && input.selected_range().is_empty()
            && let Some(trigger) = Trigger::at(&text, caret)
        {
            let mut menu = self
                .suggestions
                .take()
                .filter(|menu| menu.range.start == trigger.range.start)
                .unwrap_or_else(|| Suggestions::new(&trigger, cx));
            menu.filter(trigger, caret);
            self.suggestions = Some(menu);
            cx.notify();
        } else {
            self.dismiss_suggestions(cx);
        }
    }

    /// Close the popup and cancel any pending PDF lookup without editing the draft.
    ///
    /// # Arguments
    ///
    /// * `cx` - The view context to notify if a popup was open.
    pub(super) fn dismiss_suggestions(&mut self, cx: &mut Context<Self>) {
        if self.suggestions.take().is_some() {
            cx.notify();
        }
    }

    fn move_suggestion(&mut self, delta: isize, cx: &mut Context<Self>) {
        if let Some(menu) = &mut self.suggestions
            && !menu.matches.is_empty()
        {
            cx.stop_propagation();
            menu.selected =
                (menu.selected as isize + delta).rem_euclid(menu.matches.len() as isize) as usize;
            menu.navigated = true;
            menu.scroll.scroll_to_item(menu.selected);
            cx.notify();
        }
    }

    fn accept_suggestion_on_enter(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(menu) = &self.suggestions
            && let Some(item) = menu.matches.get(menu.selected)
        {
            let text = self.input_state.read(cx).value();
            let complete = if menu.range.start == 0 {
                // The caret can be inside a complete command, even before the
                // highlighted suggestion and the draft agree on a command group.
                SLASH_COMMANDS.iter().any(|(name, _)| {
                    let mut draft = text.split_whitespace();
                    name.split(' ').all(|word| draft.next() == Some(word))
                })
            } else {
                text[menu.range.clone()] == item.replacement(menu.force_quotes)
            };

            if menu.navigated || !complete {
                self.accept_suggestion(window, cx);
            }
        }
    }

    /// Apply one undoable edit and keep the caret before any following text.
    fn accept_suggestion(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(menu) = self.suggestions.take() else {
            return;
        };
        let Some(item) = menu.matches.get(menu.selected) else {
            return;
        };

        let mut replacement = item.replacement(menu.force_quotes);
        let mut range = menu.range;
        self.accepting_suggestion = true;
        cx.stop_propagation();
        self.input_state.update(cx, |input, cx| {
            if range.start == 0 {
                range.end = item.command_end(&input.value(), range.end);
            }

            if range.end == input.text().len() {
                replacement.push(' ');
            }

            input.set_selected_range(range, cx);
            input.replace(replacement, window, cx);
        });
        cx.notify();
    }
}
