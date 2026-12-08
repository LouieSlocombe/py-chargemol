# Releasing py-chargemol

Publishing a GitHub release triggers the PyPI upload workflow. Use the package
version in `pyproject.toml` and a matching `v<version>` tag. [Release workflow](.github/workflows/release.yml)

## Publisher setup

Create the GitHub environment `pypi` and configure its deployment rules for
release tags. Register `LouieSlocombe/py-chargemol`, workflow `release.yml`,
environment `pypi`, as a trusted publisher for the PyPI project `py-chargemol`.
Use a pending publisher for a new project or the project's publishing settings
for an existing one. [New project](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) ·
[Existing project](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)

## Prepare and verify

1. Confirm the trusted publisher settings and review the derived-work and
   source-distribution conditions in [LICENSE](LICENSE) and
   [LICENSE-CHARGEMOL](LICENSE-CHARGEMOL).
2. Set the version in [pyproject.toml](pyproject.toml), write its
   [changelog entry](CHANGELOG.md), and run `uv lock`. The API and CLI read
   the installed package version.
3. From the repository root, run the [development checks](build_tools/README.md#development),
   then build and test both distributions.

   ```bash
   uv build --no-sources --clear
   uvx --from twine twine check --strict dist/*
   uv run --isolated --no-project --with dist/*.whl python build_tools/smoke_install.py
   uv run --isolated --no-project --with dist/*.tar.gz python build_tools/smoke_install.py
   ```

   Each smoke test should print the release version after reading bundled ion
   and core densities and completing a molecular bond and QDR calculation.
   The wheel includes the density archives, `py.typed`, and both licenses.
   The source distribution also includes the lockfile, workflow guides,
   tests, and example inputs.
4. Commit the release changes, push for review, and require **All checks
   passed** on the commit to be tagged. [CI workflow](.github/workflows/ci.yml)

## Publish

1. Tag the verified commit `v<version>` and push the tag.
2. Create a GitHub release for that tag using its changelog entry as the
   release notes. Publish it when ready to upload.
3. Watch **Release**. The workflow checks the tag against the package version,
   reruns CI, and smoke-tests the wheel and source distribution. After both
   validation and build succeed, the publish job uploads those artifacts
   through the `pypi` environment.
4. Check the PyPI listing and install the exact version from the released
   checkout. [PyPI project](https://pypi.org/project/py-chargemol/)

   ```bash
   release_version="$(uv version --short)"
   uv run --isolated --no-project --with "py-chargemol==$release_version" py-chargemol --version
   ```

Resolve failed checks before publication. Replacement files for a version
already on PyPI need a new version number.
