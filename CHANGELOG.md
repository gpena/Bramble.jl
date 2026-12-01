# Changelog

User-visible changes to Bramble.jl, newest first, in the format of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Releases up to v4.3.0 are
described in their [GitHub release notes](https://github.com/gpena/Bramble.jl/releases).

A pull request that changes what users see adds a line under `Unreleased`. Tests, CI and
refactors that keep behaviour do not.

## [Unreleased]

### Added

- `CpuThreadTeams`, a third CPU execution policy built on ThreadTeams.jl, loaded as a
  package extension (#1348).
- Documentation comparing the four CPU execution policies (#1370).

### Fixed

- Element-type and NaN fixes found in the v4.3.0 review (#1349).
- Docstrings that had come loose from their methods are attached again (#1367).

[Unreleased]: https://github.com/gpena/Bramble.jl/compare/v4.3.0...HEAD
