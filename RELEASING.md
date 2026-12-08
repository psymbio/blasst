# Releasing

## Once, before the first release

1. **Check the metadata.** Author, email, home page and GitHub links are
   filled in (`pyproject.toml`, `CITATION.cff`, `NOTICE`). If the BLASST
   Standalone ZIP contains a NOTICE or attribution file, paste its text into
   `NOTICE` (Apache-2.0 asks for upstream notices to be carried forward).

2. **Create the GitHub repository and push.**

   ```bash
   git init -b main
   git add .
   git commit -m "blasst 1.0.0"
   gh repo create psymbio/blasst --public --source . --push
   ```

   (Or create an empty repository on github.com, then
   `git remote add origin https://github.com/psymbio/blasst.git && git push -u origin main`.)

   Wait for the `tests` workflow to pass on the Actions tab. It covers Python
   3.10-3.14 on Linux, macOS and Windows, the oldest supported NumPy / SciPy /
   MNE, and an install without MNE.

3. **Register the project with PyPI Trusted Publishing** (no API token is
   stored anywhere). On https://pypi.org, logged in:
   *Your account -> Publishing -> Add a new pending publisher*, with

   | Field | Value |
   |---|---|
   | PyPI project name | `blasst` |
   | Owner | `psymbio` |
   | Repository name | `blasst` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

   In the GitHub repository: *Settings -> Environments -> New environment*,
   name it `pypi`. Adding yourself as a required reviewer there makes every
   upload wait for your approval.

4. *(Recommended)* **Rehearse on TestPyPI.** Uploads to PyPI are permanent: a
   version number can never be reused, even after deleting the files.

   ```bash
   python -m pip install build twine
   python -m build
   python -m twine upload --repository testpypi dist/*
   python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ blasst
   ```

## Every release

1. Set the version in `src/blasst/__init__.py` (the only place it is stored),
   and in `CITATION.cff`. Add a section to `CHANGELOG.md`.
2. Run the tests: `python -m pip install -e ".[test]" && python -m pytest`.
3. Commit, push, and wait for the `tests` workflow to pass.
4. Publish a GitHub release whose tag is `v` + the version:

   ```bash
   gh release create v1.0.0 --title "blasst 1.0.0" --notes-file CHANGELOG.md
   ```

   Publishing the release starts the `publish` workflow, which builds the
   sdist and wheel, checks them, checks that the tag matches the version, and
   uploads to PyPI.
5. Check it: `python -m pip install blasst==1.0.0` in a fresh environment.

## Optional

- **Citable DOI.** Enable the repository on https://zenodo.org before
  publishing the GitHub release; Zenodo then archives each release and issues
  a DOI. Add it to `CITATION.cff` and the README.
- **MATLAB parity fixture.** Save a MATLAB run as described in
  `tests/test_matlab_parity.py` and run `pytest` locally; that test is skipped
  when the file is absent.
