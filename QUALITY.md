# Quality

## Required checks

GitHub Actions runs the following from `docchat` with Python 3.12 and `requirements-dev.txt` installed. [CI configuration](.github/workflows/ci.yml)

| Command | Coverage |
| --- | --- |
| `python -m pytest -q tests/test_phase0_security.py` | Phase 0 regression suite. |
| `python tests/run_all.py` | Legacy offline suite. |
| `python -m pytest -q -m integration` | Marked integration tests. |

## Test strategy

Use the [pytest configuration](docchat/pytest.ini) to select markers. The [developer guide](docchat/README.md#tests) also documents focused local commands.
