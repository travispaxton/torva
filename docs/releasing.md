# Releasing

A release is a version tag on `main`. Pushing the tag builds the release
from the tagged commit and publishes it to GitHub and PyPI.

Set `release_tag` to the version being released in each shell you use below.
For example, use `release_tag=v0.7.1` for Torva 0.7.1.

1. Work on `next`. Set the new version in `Cargo.toml` and
   `pyproject.toml`, then run `cargo update -p torva` and `uv lock` so the
   lock files match. Add an "Upgrading" section to the README for anything
   users must change.
2. Open a pull request from `next` to `main`. Once CI passes, use "Squash and
   merge" so GitHub signs the commit on `main`. A rebase merge creates a new
   commit without the original signature. Check that GitHub marks the merged
   commit as Verified before tagging it.
3. Write the release notes as a draft release for the tag.

   ```sh
   gh release create "${release_tag:?set the release tag}" --draft --title "$release_tag" --notes-file notes.md
   ```

   Publishing keeps the draft's notes. The tag is pushed in the next step.
   If there is no draft, the workflow generates notes from the commits.
4. Sign the tag on the merged commit and push it.

   ```sh
   git fetch origin
   git tag -s "${release_tag:?set the release tag}" -m "$release_tag" origin/main
   git push origin "refs/tags/$release_tag"
   ```

Pushing the tag runs [the release workflow](../.github/workflows/release.yml):

- It refuses the tag unless it matches both version files and the commit is
  on `main`.
- It runs CI, builds the source distribution and the wheels, and installs and
  smoke tests each wheel on its target platform.
- It attaches them to the release and publishes it.
- It uploads the release's files to PyPI, in the `pypi` environment.

Push the tag yourself. A tag pushed by a workflow's own token doesn't start
other workflows.

If a step fails, open the run on GitHub and choose "Re-run failed jobs". If
the code needs a fix and the GitHub release is still a draft or absent, delete
the tag, merge the fix to `main`, and tag again. Once the release is public on
GitHub or PyPI, use a new version for code changes.

```sh
git push origin ":refs/tags/${release_tag:?set the release tag}"
git tag -d "$release_tag"
```
