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
- Enzyme differentiates the ghost-space matrix-free product under `CpuThreaded` in forward
  and reverse mode; forward mode used to abort (#1345).
- The docstrings of `semidiscretize` and `semidiscretize_rhs` say that a semidiscretisation
  serves one task at a time, and what each task must own (#1352).
- Three lower bounds were too low, found by a new Weekly job that tests the lowest versions.
  PrecompileTools needs 1.3.3, since earlier versions reach for `Base.StaticData`, which
  Julia 1.13 renamed. The Sparspak extension needs Sparspak 0.3.10, the first with the
  `allow_pattern_change` keyword it passes, and the MUMPS extension needs MUMPS 1.7, the
  first whose `Mumps` type has the three parameters it names.

[Unreleased]: https://github.com/gpena/Bramble.jl/compare/v4.3.0...HEAD
