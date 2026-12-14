# Contributing to vAi

The contribution guide is part of the documentation:

- [Contribution workflow and automated checks](docs/en/contributing/workflow.md)
  ([한국어](docs/ko/contributing/workflow.md)): what to set up once, the checks a
  commit and a pull request run, how to fix a failed check, and the rules for
  branches, commit messages and versions.
- [Code conventions](docs/en/contributing/workflow.md#5-code-conventions)
  ([한국어](docs/ko/contributing/workflow.md#5-코드-컨벤션)): names, braces and namespaces.
- Writing [a model](docs/en/05-build/models.md),
  [a group](docs/en/05-build/groups.md) and
  [a node and its kernel](docs/en/05-build/nodes.md), and the rules a contributed
  [model](docs/en/contributing/models.md), [group](docs/en/contributing/groups.md)
  or [node](docs/en/contributing/nodes.md) follows, such as the Python binding and
  the test a new node comes with.

## Setup

```bash
pip install pre-commit && pre-commit install               # format and lint at commit time
python .github/scripts/clang-tidy-staged.py --setup        # if you change C++: turns the clang-tidy hook on
```

## Contributor License Agreement

Sign the [Contributor License Agreement](CLA.md) once, on your first pull
request. The CLA assistant posts a signing link on the pull request, and its
`license/cla` check passes after you sign. A pull request is merged only after
this check passes.

## Branches, commits and pull requests

- **Branch**: `<type>/<short-description>` from `master`, for example
  `feat/reshape-op` or `fix/model-loader-crash`. One branch and one pull
  request per piece of work.
- **Commit subject and pull request title**: `type(scope): description`, after
  [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/). The
  types are `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`,
  `style` and `chore`; the scope is optional.

  ```text
  feat(graph): add reshape operation
  fix(loader): reject truncated model files
  ```

- **Incompatible change**: `!` after the type, and a `BREAKING CHANGE:`
  paragraph that says what breaks and how to move over.
- **Merge**: two approvals from the maintainers. A pull request from a fork is
  squash-merged, so its title becomes the commit on `master`. One from a branch
  of this repository gets a merge commit, so each of its commits has to follow
  the format.
- **Checks**: a pull request is checked on the lines it changes, and a new
  node comes with its Python binding and its test.

## Versions

Tags are `vMAJOR.MINOR.PATCH`, after [SemVer](https://semver.org/). From `1.0`,
a `feat` raises MINOR, a `fix` or `perf` raises PATCH, and a breaking change
raises MAJOR.
