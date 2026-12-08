# Releasing

A release is a version tag on `main`. Pushing the tag builds the release
from the tagged commit and publishes it to GitHub and PyPI.

1. Work on `next`. Set the new version in `Cargo.toml` and
   `pyproject.toml`, then run `cargo update -p torva` and `uv lock` so the
   lock files match. Add an "Upgrading" section to the README for anything
   users must change.
2. Open a pull request from `next` to `main`. CI runs on it. Merge it with
   "Rebase and merge", so `main` gets the release commit as is.
3. Write the release notes as a draft release for the tag:
   `gh release create v0.6.0 --draft --title v0.6.0 --notes-file notes.md`.
   A draft creates no tag, and publishing keeps its notes. Without a draft,
   the release gets notes generated from the commits.
4. Tag the merged commit and push the tag:

   ```sh
   git fetch origin
   git tag v0.6.0 origin/main
   git push origin v0.6.0
   ```

Pushing the tag runs [the release workflow](../.github/workflows/release.yml):

- It refuses the tag unless it matches both version files and the commit is
  on `main`.
- It runs CI, then builds the wheels and the source distribution.
- It attaches them to the release and publishes it.
- It uploads the release's files to PyPI, in the `pypi` environment.

Push the tag yourself. A tag pushed by a workflow's own token doesn't start
other workflows.

If a step fails, open the run on GitHub and choose "Re-run failed jobs". If
the code needs a fix, delete the tag, merge the fix to `main`, and tag again.
Do this only while nothing is on PyPI: PyPI never accepts the same version
twice, so after an upload, release a new version instead.

```sh
git push origin :refs/tags/v0.6.0
git tag -d v0.6.0
```
