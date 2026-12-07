# ADR-0054: EuroWindWakes Release Selection

- Status: Accepted
- Date: 2026-12-07
- Supersedes: None

## Context

EuroWindWakes publishes its offshore turbine database and corresponding
power curves on Zenodo. Hard-coded file URLs and a shared output directory
can leave callers with stale files or files from different releases.

## Decision

`eww2foxes` resolves `latest` through Zenodo at download time. `--version vN`
selects a published version and `--list-versions` discovers available versions.
The downloader uses both assets from the same record and publishes them
together in `<out_dir>/vN/` after checking the published checksums and the
presence of the database's required curves. Failed lookups or downloads do
not fall back to an older release.

## Compatibility And Migration

The file names and `add_from_eww` input formats do not change. Use the new
version subdirectory when passing the downloaded files to the reader.
Previously downloaded files are left untouched and can still be read directly
without a network connection. Explicit URL overrides still use the specified
output directory directly and do not populate a published-release cache.

## Consequences

- New upstream releases are available without a FOXES update when the file
  naming and input formats remain compatible.
- Discovering or selecting a release requires current Zenodo metadata, even
  when the version's files have already been downloaded.

## Verification

[Downloader tests](../../tests/0_consistency/input/test_from_eww.py) cover
release discovery, paging, per-version reuse, and failed or incomplete
downloads.

## Alternatives Considered

- Hard-code the latest version in FOXES: every new data release would require
  another code change.
- Overwrite one shared directory: pinned and latest releases could not
  coexist, and partial updates could mix assets from different versions.
