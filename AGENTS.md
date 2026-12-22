# Repository Instructions

These rules apply to all contributors. Read the relevant guides and scoped
instructions before acting. A scoped instruction may override this file only
explicitly and with justification.

| Work | Required guide |
|---|---|
| Structure, ownership, model lifecycle and parallelization | [Architecture](docs/architecture.md), including [HPC design scenarios](docs/architecture.md#hpc-design-scenarios) |
| Vocabulary, symbols, dimensions and types | [Naming conventions](docs/naming-conventions.md) |
| Public Python documentation | [Docstrings](docs/docstrings.md) |
| Setup, code quality, dependency boundaries and validation | [Development](docs/development.md) |
| Data handling and AI-tool use | [Data classification and scoped releases](docs/data-classification.md) |
| UI, visual design or brand assets | [Design policy](docs/architecture.md#design-policy) and [scoped visualization conventions](.github/instructions/visualization.instructions.md) |
| Durable architectural and naming decisions | [ADR index and authoring rules](docs/adr/README.md) |

## Working Protocol

- Ask before implementing when requirements are materially unclear.
- Consult the user and obtain approval before introducing any new abstraction.
- Keep each change focused; do not refactor unrelated code or add dependencies
  without justification.

## Development Direction

Follow [forward-only development](docs/development.md#forward-only-development).

## Engineering Rules

Priority: Security > Correctness > Tests > Documentation > Modularity > Style.
Follow [code quality](docs/development.md#code-quality),
[dependency approval](docs/development.md#dependency-boundaries), and
[environment setup](docs/development.md#environment-and-dependencies).

## Completion Gate

Follow [development closure](docs/development.md#development-closure) and its
[completion report](docs/development.md#completion-report). Before a release,
follow the [before-release review](docs/development.md#before-release-review).
