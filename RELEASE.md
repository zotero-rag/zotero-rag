# Releasing

CD (`.github/workflows/cd.yml`) runs when a `v*` tag is pushed. It builds `zqa` with the `dist` profile for Linux (x86_64, aarch64) and Apple Silicon, runs `zqa`'s tests with the live API keys, and packages each binary with `README.md`, `LICENSE` and `CHANGELOG.md`. Once every platform has passed, it attests the tarballs and uploads them to the GitHub release for the tag. It takes about an hour.

CD does **not** bump versions, publish to crates.io, or write the release notes. Those are the steps below.

## Before tagging

1. Check the milestone in Linear is done, or move what's left to the next one.
2. Add the release to `CHANGELOG.md` and update `README.md`, including the version in the `cargo install zqa@...` line. Make the same changes in `crates/zqa/README.md`, and check that the READMEs of the library crates being published still match their APIs. crates.io shows each crate's own README, and it can only be changed by publishing another version.
3. Bump the version of every crate whose code changed since its last crates.io release. While a crate is at 0.x, a breaking change bumps the minor version. To see what changed:

   ```bash
   git diff --stat <last tag> -- crates/<crate>
   ```

   The crates were at the root of the repo in v0.1.0, so to compare with that tag, use `git diff --stat v0.1.0:<crate> HEAD:crates/<crate>`.

   Then update the matching version requirements in `[workspace.dependencies]` in the root `Cargo.toml`, and the `zqa` requirement in `crates/zqa-gui/Cargo.toml`.

   For v0.2.0, compared with v0.1.0:

   | Crate | On crates.io | Bump to |
   | --- | --- | --- |
   | `zqa` | 0.1.0 | 0.2.0 (CD names the tarballs after this version, so it must match the tag) |
   | `zqa-rag` | 0.2.0 | 0.3.0 (breaking API changes) |
   | `zqa-pdftools` | 0.2.0 | 0.3.0 (a public constant was removed) |
   | `zqa-macros`, `zqa-macros-proc` | 0.1.0 | unchanged, don't republish |
   | `zqa-gui` | not published | build from source only |

4. Run `cargo update --workspace` to update the crate versions in `Cargo.lock`, then check it with `cargo build --locked`. CD builds with `--locked` and fails if the lockfile is out of date.
5. Do a dry run of the crates.io publish, skipping the crates that aren't being published:

   ```bash
   cargo publish --workspace --exclude zqa-gui --exclude zqa-macros --exclude zqa-macros-proc --dry-run
   ```

6. Merge all of this to `master`.
7. Rehearse the release by running CD on `master`. This builds and tests every platform but publishes nothing:

   ```bash
   gh workflow run cd.yml --ref master
   ```

## Release

8. Tag `master` and push the tag, which starts CD:

   ```bash
   git tag -a v0.2.0 -m "v0.2.0"
   git push origin v0.2.0
   ```

9. Once CD passes, check the GitHub release has the three tarballs and that `gh attestation verify <tarball> --repo zotero-rag/zotero-rag` accepts them, and add release notes (the CHANGELOG entry, or GitHub's "Generate release notes"). CD creates the release with an empty body.
10. Publish to crates.io. Do this after CD passes, since a crates.io release can only be yanked, not deleted. `cargo publish --workspace` (same `--exclude` flags as above, without `--dry-run`) publishes in dependency order. By hand, the order is `zqa-macros-proc`, `zqa-macros`, `zqa-pdftools`, `zqa-rag`, then `zqa`.
11. Check `cargo install zqa@<version>` works, then mark the milestone done in Linear.
