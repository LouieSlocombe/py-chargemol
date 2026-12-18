# Releasing py-chargemol

**Publishing a GitHub release starts the [PyPI upload workflow](.github/workflows/release.yml).**
Prepare the release on a tested commit. The tag must match the version in
[pyproject.toml](pyproject.toml) with a leading `v`.

## Publisher setup

Check that the GitHub environment and the PyPI trusted publisher both use
the name `pypi` for the deployment environment.

<details>
<summary>Configure the publisher for a new or existing project</summary>

Create the `pypi` environment on GitHub and configure its deployment rules
for release tags. On PyPI, use a [pending publisher for a new project](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
or the [publishing settings for an existing project](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).

| Setting | Value |
| --- | --- |
| PyPI project | `py-chargemol` |
| GitHub owner | `LouieSlocombe` |
| Repository | `py-chargemol` |
| Workflow | `release.yml` |
| Environment | `pypi` |

</details>

## Prepare and verify

1. Review the derived-work and source-distribution conditions in
   [LICENSE](LICENSE) and [LICENSE-CHARGEMOL](LICENSE-CHARGEMOL).
2. Set the version in [pyproject.toml](pyproject.toml), add a
   [changelog entry](CHANGELOG.md) and run `uv lock`. The API and CLI read
   the installed package version.
3. Run the [development checks](build_tools/README.md#development), then
   build and test both distributions using the commands below.
4. Commit the changes and push for review. Wait for
   [**All checks passed**](.github/workflows/ci.yml) on the exact commit
   you plan to tag.

<details>
<summary>Build the wheel and source distribution and test each installation</summary>

Run these commands from the repository root. The first command clears
`dist/` before building.

```bash
uv build --no-sources --clear
uvx --from twine twine check --strict dist/*
uv run --isolated --no-project --with dist/*.whl python build_tools/smoke_install.py
uv run --isolated --no-project --with dist/*.tar.gz python build_tools/smoke_install.py
```

Each [smoke test](build_tools/smoke_install.py) reads the bundled ion and
core densities, computes molecular bond orders and QDR charges, then prints
the release version and `standalone density calculation passed`.

The wheel includes the density archives, `py.typed` and both licenses.
The source distribution also includes the lockfile, workflow guides, tests
and example inputs.

</details>

## Publish

1. Tag the verified commit `v<version>` and push the tag.
2. Create a GitHub release for that tag. Use its changelog entry for the
   notes and publish when ready to upload.
3. Watch **Release**. It checks the tag, reruns CI and tests both
   distributions. Once validation and build succeed, the publish job
   uploads the artifacts through the `pypi` environment.
4. Check the [PyPI listing](https://pypi.org/project/py-chargemol/).
   From the released checkout, install the exact published version in an
   isolated environment and verify that the CLI prints the expected version.

```bash
release_version="$(uv version --short)"
uv run --isolated --no-project --with "py-chargemol==$release_version" py-chargemol --version
```

Resolve failed checks before publication. If files already published on
PyPI need to change, prepare a new version.
