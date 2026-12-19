use std::num::NonZeroUsize;

use thiserror::Error;

pub(crate) enum BatchCommand {
    Cancel(usize),
    CheckStatus,
    Create,
}

pub(crate) enum Command {
    Batch(BatchCommand),
    CheckHealth,
    Config,
    Dedup,
    Docs(DocsCommand),
    Doctor,
    DoNothing,
    Help,
    Index,
    NewConversation,
    Process { limit: Option<NonZeroUsize> },
    Query { text: String },
    Quit,
    Resume,
    Search { query: String },
    Stats,
}

pub(crate) enum DocsCommand {
    Clear,
    List,
    Remove { key: String },
}

#[derive(Debug, Error)]
pub(crate) enum CommandParseError {
    #[error("invalid command: {0}")]
    InvalidCommand(String),
}

pub(crate) fn parse_command(command: &str) -> Result<Command, CommandParseError> {
    match command {
        "" => Ok(Command::DoNothing),
        "/checkhealth" => Ok(Command::CheckHealth),
        "/config" => Ok(Command::Config),
        "/dedup" => Ok(Command::Dedup),
        "/doctor" => Ok(Command::Doctor),
        "/help" | "help" | "?" => Ok(Command::Help),
        "/index" => Ok(Command::Index),
        "/new" => Ok(Command::NewConversation),
        "/process" => Ok(Command::Process { limit: None }),
        "/resume" => Ok(Command::Resume),
        "/stats" => Ok(Command::Stats),
        "/quit" | "/exit" | "quit" | "exit" => Ok(Command::Quit),
        query if query.starts_with('/') => {
            // Handle commands that take subcommands
            if let Some(("/process", limit)) = query.split_once(char::is_whitespace) {
                let limit = limit.trim().parse().map_err(|_| {
                    CommandParseError::InvalidCommand(
                        "Expected a positive integer after /process.".into(),
                    )
                })?;

                return Ok(Command::Process { limit: Some(limit) });
            }

            if let Some(search_term) = query.strip_prefix("/search") {
                let search_term = search_term.trim();
                if search_term.is_empty() {
                    return Err(CommandParseError::InvalidCommand(
                        "Please provide a search term after /search.".to_string(),
                    ));
                }

                return Ok(Command::Search {
                    query: search_term.to_string(),
                });
            }

            if let Some(subcmd) = query.strip_prefix("/batch") {
                let subcmd = subcmd.trim();
                let parts: Vec<&str> = subcmd.splitn(2, ' ').collect();

                return match parts[0] {
                    "cancel" => {
                        let id = parts
                            .get(1)
                            .and_then(|key| key.trim().parse::<usize>().ok());

                        match id {
                            None => Err(CommandParseError::InvalidCommand(format!(
                                "Invalid parameter to /batch cancel: '{}', expected a number.",
                                parts.get(1).copied().unwrap_or("")
                            ))),
                            Some(id) => Ok(Command::Batch(BatchCommand::Cancel(id))),
                        }
                    }
                    "check" => Ok(Command::Batch(BatchCommand::CheckStatus)),
                    "create" => Ok(Command::Batch(BatchCommand::Create)),
                    _ => Err(CommandParseError::InvalidCommand(format!(
                        "Invalid subcommand to /batch: {subcmd}"
                    ))),
                };
            }

            if let Some(subcmd) = query.strip_prefix("/docs") {
                let subcmd = subcmd.trim();
                let parts: Vec<&str> = subcmd.splitn(2, ' ').collect();

                return match parts[0] {
                    "clear" => Ok(Command::Docs(DocsCommand::Clear)),
                    "list" => Ok(Command::Docs(DocsCommand::List)),
                    "remove" => {
                        let key = parts
                            .get(1)
                            .map(|key| key.trim())
                            .filter(|key| !key.is_empty());
                        match key {
                            Some(key) => Ok(Command::Docs(DocsCommand::Remove {
                                key: key.to_string(),
                            })),
                            None => Err(CommandParseError::InvalidCommand(
                                "Please provide a key after /docs remove.".to_string(),
                            )),
                        }
                    }
                    _ => Err(CommandParseError::InvalidCommand(format!(
                        "Invalid subcommand to /docs: {subcmd}"
                    ))),
                };
            }

            Err(CommandParseError::InvalidCommand(query.to_string()))
        }
        query => {
            // Check for a threshold to ensure this isn't an accidental Enter-hit.
            #[allow(clippy::items_after_statements)]
            const MIN_QUERY_LENGTH: usize = 10;

            if query.len() < MIN_QUERY_LENGTH {
                return Err(CommandParseError::InvalidCommand(query.to_string()));
            }

            Ok(Command::Query { text: query.into() })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Command, CommandParseError, DocsCommand, parse_command};
    use crate::cli::placeholder::SLASH_COMMANDS;

    #[test]
    fn test_all_suggested_commands_parse() {
        for &(name, _) in SLASH_COMMANDS {
            let argument = match name {
                "/search" | "/docs remove" => " paper",
                "/batch cancel" => " 1",
                _ => "",
            };

            if let Err(error) = parse_command(&format!("{name}{argument}")) {
                panic!("suggested command {name} did not parse: {error}");
            }
        }
    }

    #[test]
    fn test_parse_process_command() {
        assert!(matches!(
            parse_command("/process"),
            Ok(Command::Process { limit: None })
        ));
        assert!(matches!(
            parse_command("/process  25"),
            Ok(Command::Process { limit: Some(limit) }) if limit.get() == 25
        ));

        for command in [
            "/process 0",
            "/process -1",
            "/process abc",
            "/process 1 2",
            "/process2",
        ] {
            assert!(parse_command(command).is_err(), "{command}");
        }
    }

    #[test]
    fn test_parse_search_command() {
        match parse_command("/search a") {
            Ok(Command::Search { query }) => assert_eq!(query, "a"),
            Ok(_) => panic!("unexpected command variant"),
            Err(err) => panic!("unexpected parse error: {err}"),
        }
    }

    #[test]
    fn test_parse_docs_remove_requires_key() {
        assert!(matches!(
            parse_command("/docs remove"),
            Err(CommandParseError::InvalidCommand(message))
                if message == "Please provide a key after /docs remove."
        ));
    }

    #[test]
    fn test_parse_docs_remove_command() {
        match parse_command("/docs remove paper.pdf") {
            Ok(Command::Docs(DocsCommand::Remove { key })) => assert_eq!(key, "paper.pdf"),
            Ok(_) => panic!("unexpected command variant"),
            Err(err) => panic!("unexpected parse error: {err}"),
        }
    }

    #[test]
    fn test_parse_short_query_is_invalid() {
        assert!(matches!(
            parse_command("short"),
            Err(CommandParseError::InvalidCommand(message)) if message == "short"
        ));
    }
}
