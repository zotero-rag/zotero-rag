use std::path::{Path, PathBuf};
use std::{env, fs};

use rustyline::{Config, EditMode};

/// Build a rustyline [`Config`] using the edit mode detected from the user's readline or editline
/// configuration.
///
/// # Returns
///
/// A [`Config`] configured with the detected [`EditMode`].
#[must_use]
pub fn get_readline_config() -> Config {
    Config::builder().edit_mode(get_edit_mode()).build()
}

/// Get the edit mode (emacs or vi) from either the readline (GNU) or editline (BSD) configs. The
/// preference is:
///
/// GNU readline: `INPUTRC` > `~/.inputrc` > `/etc/inputrc`
/// BSD editline: `EDITRC` > `./.editrc` > `~/.editrc`
///
/// # Returns
///
/// The current [`EditMode`] (emacs or vi).
fn get_edit_mode() -> EditMode {
    match env::consts::OS {
        "macos" => match get_editrc_edit_mode() {
            Some(mode) => mode,
            _ => get_inputrc_edit_mode(),
        },
        "linux" => get_inputrc_edit_mode(),
        // No standard on Windows, so default to emacs; BSD not supported.
        _ => EditMode::Emacs,
    }
}

/// Attempt to find an editline config in priority order (`EDITRC` > `cwd/.editrc` >
/// `home_dir/.editrc`).
///
/// # Arguments
///
/// * `cwd` - The working directory to check for `.editrc`, if available.
/// * `home_dir` - The user's home directory to check for `.editrc`, if available.
///
/// # Returns
///
/// The path to the editline config file if found, or `None` otherwise.
fn find_editrc(cwd: Option<&Path>, home_dir: Option<&Path>) -> Option<PathBuf> {
    if let Ok(path) = env::var("EDITRC").map(PathBuf::from) {
        return Some(path);
    }

    for dir in [cwd, home_dir].into_iter().flatten() {
        let path = dir.join(".editrc");

        if path.exists() {
            return Some(path);
        }
    }

    None
}

/// Attempt to get the edit mode from the editline config using explicit lookup directories.
///
/// # Arguments
///
/// * `cwd` - The working directory to check for `.editrc`, if available.
/// * `home_dir` - The user's home directory to check for `.editrc`, if available.
///
/// # Returns
///
/// `Some(EditMode)` if an editline config is found and readable (defaulting to [`EditMode::Emacs`]
/// if `bind -v` is unset), or `None` otherwise.
fn get_editrc_edit_mode_in(cwd: Option<&Path>, home_dir: Option<&Path>) -> Option<EditMode> {
    let editrc_path = find_editrc(cwd, home_dir)?;
    let contents = fs::read_to_string(editrc_path).ok()?;

    let has_vi = contents
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(str::trim)
        .any(|line| line == "bind -v");

    if has_vi {
        return Some(EditMode::Vi);
    }

    Some(EditMode::Emacs)
}

/// Attempt to get the edit mode from the editline config.
///
/// # Returns
///
/// `Some(EditMode)` if either `EDITRC` or an editline config in the current working directory or
/// home directory is found and readable (defaulting to [`EditMode::Emacs`] if unset), or `None`
/// otherwise.
fn get_editrc_edit_mode() -> Option<EditMode> {
    let cwd = env::current_dir().ok();
    let home_dir = env::home_dir();

    get_editrc_edit_mode_in(cwd.as_deref(), home_dir.as_deref())
}

/// Attempt to find a readline config in priority order (`INPUTRC` > `home_dir/.inputrc` >
/// `system_inputrc`).
///
/// # Arguments
///
/// * `home_dir` - The user's home directory to check for `.inputrc`, if available.
/// * `system_inputrc` - The system-wide fallback config path (such as `/etc/inputrc`).
///
/// # Returns
///
/// The path to the readline config file if found, or `None` otherwise.
fn find_inputrc(home_dir: Option<&Path>, system_inputrc: &Path) -> Option<PathBuf> {
    if let Ok(path) = env::var("INPUTRC").map(PathBuf::from) {
        return Some(path);
    }

    if let Some(dir) = home_dir {
        let path = dir.join(".inputrc");

        if path.exists() {
            return Some(path);
        }
    }

    if system_inputrc.exists() {
        return Some(system_inputrc.to_path_buf());
    }

    None
}

/// Attempt to get the edit mode from the readline config using explicit lookup paths.
///
/// From `man 3 readline`:
/// The name of this file is taken from the value of the `INPUTRC` environment variable. If that
/// variable is unset, the default is `~/.inputrc`. If that file does not exist or cannot be read,
/// readline looks for `/etc/inputrc`.
///
/// # Arguments
///
/// * `home_dir` - The user's home directory to check for `.inputrc`, if available.
/// * `system_inputrc` - The system-wide fallback config path (such as `/etc/inputrc`).
///
/// # Returns
///
/// The configured [`EditMode`], defaulting to [`EditMode::Emacs`] if no config is found, it cannot
/// be read, or vi mode is not set.
fn get_inputrc_edit_mode_in(home_dir: Option<&Path>, system_inputrc: &Path) -> EditMode {
    let Some(inputrc_path) = find_inputrc(home_dir, system_inputrc) else {
        return EditMode::Emacs;
    };

    let Ok(contents) = fs::read_to_string(inputrc_path) else {
        return EditMode::Emacs;
    };

    let has_vi = contents
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(str::trim)
        .any(|line| line == "set editing-mode vi" || line == "set -o vi");

    if has_vi {
        return EditMode::Vi;
    }

    EditMode::Emacs
}

/// Attempt to get the edit mode from the readline config.
///
/// # Returns
///
/// The configured [`EditMode`], defaulting to [`EditMode::Emacs`] if no config is found or vi mode
/// is not set.
fn get_inputrc_edit_mode() -> EditMode {
    let home_dir = env::home_dir();
    get_inputrc_edit_mode_in(home_dir.as_deref(), Path::new("/etc/inputrc"))
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};

    use rustyline::EditMode;
    use serial_test::serial;

    use super::{find_editrc, find_inputrc, get_editrc_edit_mode_in, get_inputrc_edit_mode_in};

    #[test]
    #[serial]
    fn test_find_editrc() {
        let cwd = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let cwd_editrc = cwd.path().join(".editrc");
        let home_editrc = home.path().join(".editrc");

        File::create(&cwd_editrc).unwrap();
        File::create(&home_editrc).unwrap();

        let path = temp_env::with_var_unset("EDITRC", || {
            find_editrc(Some(cwd.path()), Some(home.path()))
        });

        assert_eq!(path, Some(cwd_editrc));
    }

    #[test]
    #[serial]
    fn test_find_editrc_in_home() {
        let cwd = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();

        let missing = temp_env::with_var_unset("EDITRC", || {
            find_editrc(Some(cwd.path()), Some(home.path()))
        });

        assert_eq!(missing, None);

        let home_editrc = home.path().join(".editrc");
        File::create(&home_editrc).unwrap();

        let path = temp_env::with_var_unset("EDITRC", || {
            find_editrc(Some(cwd.path()), Some(home.path()))
        });

        assert_eq!(path, Some(home_editrc.clone()));

        let without_cwd =
            temp_env::with_var_unset("EDITRC", || find_editrc(None, Some(home.path())));

        assert_eq!(without_cwd, Some(home_editrc));
    }

    #[test]
    #[serial]
    fn test_find_editrc_prioritizes_env() {
        let cwd = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let env_editrc = home.path().join("custom_editrc");

        File::create(cwd.path().join(".editrc")).unwrap();
        File::create(home.path().join(".editrc")).unwrap();

        let path = temp_env::with_var("EDITRC", Some(env_editrc.as_path()), || {
            find_editrc(Some(cwd.path()), Some(home.path()))
        });

        assert_eq!(path, Some(env_editrc));
    }

    #[test]
    #[serial]
    fn test_find_inputrc_in_home() {
        let home = tempfile::tempdir().unwrap();
        let system_dir = tempfile::tempdir().unwrap();
        let system_inputrc = system_dir.path().join("inputrc");

        let missing = temp_env::with_var_unset("INPUTRC", || {
            find_inputrc(Some(home.path()), system_inputrc.as_path())
        });

        assert_eq!(missing, None);

        File::create(&system_inputrc).unwrap();

        let from_system = temp_env::with_var_unset("INPUTRC", || {
            find_inputrc(Some(home.path()), system_inputrc.as_path())
        });

        assert_eq!(from_system.as_deref(), Some(system_inputrc.as_path()));

        let from_system_without_home =
            temp_env::with_var_unset("INPUTRC", || find_inputrc(None, system_inputrc.as_path()));

        assert_eq!(from_system_without_home, Some(system_inputrc.clone()));

        let home_inputrc = home.path().join(".inputrc");
        File::create(&home_inputrc).unwrap();

        let from_home = temp_env::with_var_unset("INPUTRC", || {
            find_inputrc(Some(home.path()), system_inputrc.as_path())
        });

        assert_eq!(from_home, Some(home_inputrc));
    }

    #[test]
    #[serial]
    fn test_find_inputrc_prioritizes_env() {
        let home = tempfile::tempdir().unwrap();
        let system_dir = tempfile::tempdir().unwrap();
        let system_inputrc = system_dir.path().join("inputrc");
        let env_inputrc = home.path().join("custom_inputrc");

        File::create(home.path().join(".inputrc")).unwrap();
        File::create(&system_inputrc).unwrap();

        let path = temp_env::with_var("INPUTRC", Some(env_inputrc.as_path()), || {
            find_inputrc(Some(home.path()), system_inputrc.as_path())
        });

        assert_eq!(path, Some(env_inputrc));
    }

    #[test]
    #[serial]
    fn test_get_editrc_edit_mode() {
        let cwd = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let editrc_path = cwd.path().join(".editrc");

        temp_env::with_var_unset("EDITRC", || {
            let no_config = get_editrc_edit_mode_in(Some(cwd.path()), Some(home.path()));
            assert_eq!(no_config, None);

            fs::write(&editrc_path, "bind -v").unwrap();
            let with_vi_config = get_editrc_edit_mode_in(Some(cwd.path()), Some(home.path()));
            assert_eq!(with_vi_config, Some(EditMode::Vi));

            fs::write(&editrc_path, "# bind -v\nfoo").unwrap();
            let with_emacs_config = get_editrc_edit_mode_in(Some(cwd.path()), Some(home.path()));
            assert_eq!(with_emacs_config, Some(EditMode::Emacs));
        });

        let missing_env = cwd.path().join("missing_editrc");

        let unreadable = temp_env::with_var("EDITRC", Some(missing_env.as_path()), || {
            get_editrc_edit_mode_in(Some(cwd.path()), Some(home.path()))
        });

        assert_eq!(unreadable, None);
    }

    #[test]
    #[serial]
    fn test_get_inputrc_edit_mode() {
        let home = tempfile::tempdir().unwrap();
        let system_inputrc = home.path().join("missing_system_inputrc");
        let env_inputrc = home.path().join("custom_inputrc");
        let home_inputrc = home.path().join(".inputrc");

        let no_config = temp_env::with_var_unset("INPUTRC", || {
            get_inputrc_edit_mode_in(Some(home.path()), system_inputrc.as_path())
        });

        assert_eq!(no_config, EditMode::Emacs);

        fs::write(&env_inputrc, "foo\nset editing-mode vi").unwrap();

        let with_vi_config = temp_env::with_var("INPUTRC", Some(env_inputrc.as_path()), || {
            get_inputrc_edit_mode_in(Some(home.path()), system_inputrc.as_path())
        });

        assert_eq!(with_vi_config, EditMode::Vi);

        fs::write(&home_inputrc, "set -o vi").unwrap();

        let with_short_vi_config = temp_env::with_var_unset("INPUTRC", || {
            get_inputrc_edit_mode_in(Some(home.path()), system_inputrc.as_path())
        });

        assert_eq!(with_short_vi_config, EditMode::Vi);

        fs::write(&home_inputrc, "# set editing-mode vi\nfoo").unwrap();

        let with_emacs_config = temp_env::with_var_unset("INPUTRC", || {
            get_inputrc_edit_mode_in(Some(home.path()), system_inputrc.as_path())
        });

        assert_eq!(with_emacs_config, EditMode::Emacs);
    }
}
