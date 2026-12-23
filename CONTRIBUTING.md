# Contributing to eris

Bug reports, questions and pull requests are welcome at
[adimascf/eris](https://github.com/adimascf/eris).

## Reporting a problem

Open an issue with:

- the eris version (`eris --version`) and the command you ran;
- what you expected and what you got, with the relevant rows of the report;
- if you can share it, a small assembly (GFA or fasta) and target file that show the problem.

## Making a change

1. Open an issue first for anything larger than a typo, so we can agree on the approach.
2. Fork the repository and branch off `main`. `main` is protected: every change goes in through a pull request, and the
   test workflow must pass before it can merge.
3. Set up the environment with `make dev` (needs [uv](https://docs.astral.sh/uv/)).
4. Add or update tests with the change. Each bug fix gets a test that fails without it.
5. Before you push, run:

   ```bash
   uv run python -m pytest       # tests; those that need the benchmark data in data/ skip without it
   uvx ruff check --no-fix       # lint
   uv run mypy                   # type check; don't add errors
   ```

6. In the pull request, say which issue it closes and what you checked.

## Releases

Versions come from git tags (`hatch-vcs`): tagging `vX.Y.Z` on `main` sets the version. Publishing to PyPI is a manual
run of the publish workflow.
