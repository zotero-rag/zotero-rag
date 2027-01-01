# Update Log

## 2027-01-01
* **Update**: Updated [zqa-gui](/gui.md) for GPUI Kit 1.2 and the Rust 1.100 minimum

## 2026-12-31
* **Update**: Documented LanceDB URI resolution in `LanceZoteroStore::from_schema` on [zqa CLI](/cli.md) and [Runtime Configuration](/configuration.md)

## 2026-12-29
* **Update**: Documented how `/process` finds and updates changed PDFs
* **Update**: Documented when `/batch check` replaces stored rows

## 2026-12-27
* **Update**: Documented how PDFs with no extractable text are handled

## 2026-12-26
* **Update**: Documented how `/process` refreshes stored metadata and updates the search indices
* **Update**: Documented how searches group PDFs by paper

## 2026-12-25
* **Update**: Documented the store's columns, schema versioning, and startup migration
* **Update**: Documented how `/dedup` treats papers with several PDFs

## 2026-12-10
* **Update**: Absorbed 250+ commits: EngineEvent architecture and Session API, native replay and AgentEvent in zqa-rag, GUI history/settings/prompts, pricing tiers, config env handling moved to zqa, PDF math-rule and Type 3 fixes, dist profile and CI changes

## 2026-08-26
* **Update**: Documented reasoning ContentType, OpenRouter reasoning replay, asymmetric embedding input_type, and OpenAI embedding_dims config
* **Creation**: Added zqa-gui concept for the new GPUI desktop front-end
* **Update**: Absorbed 60+ commits: new zqa-gui crate, crates/ workspace move, system prompts and reasoning effort, backend-agnostic checkhealth, and PDF font/word-boundary improvements

## 2026-07-30
* **Update**: Documented shared agentic loop with tool-iteration limit, usage/pricing tracking, multi-CMap font decoding, and CID-font text skipping

## 2026-07-12
* **Update**: Clarified configuration source precedence and the default database location.
* **Creation**: Added a system, component, configuration, and development reference for the workspace.
* **Initialization**: Created bundle structure.
