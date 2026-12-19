"""Guard for ADR-099 and ADR-116: ``.env.example`` lists only variables that the code reads.

The file is a promise: every variable it lists is one that NeuroDrive reads (CLAUDE.md §5). For
two months it listed two names that no code read (limitation L0.1). This test keeps the promise
honest, in three sets:

* F, the names the file assigns: every line ``NAME=value`` that is not a comment (an optional
  leading ``export`` is allowed).
* R, the names of F that some ``.py`` file under ``src/neurodrive``, or some ``.ts`` file directly
  in ``web/`` (the configuration of the web app and its browser tests), quotes as ``"NAME"`` or
  ``'NAME'``, which is how code passes a name to ``os.environ`` or to ``portFrom``.
* F − R, the names listed but never read. The test passes when it is empty.

The test only reads the placeholder file ``.env.example``, never a real ``.env``.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = ROOT / ".env.example"
SRC = ROOT / "src" / "neurodrive"
WEB = ROOT / "web"

_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


def assigned_names(text: str) -> list[str]:
    """F: the names assigned on the non-comment lines of an env file, in file order."""
    names = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = _ASSIGNMENT.match(line)
        if match:
            names.append(match.group(1))
    return names


def source_files(src: Path, web: Path) -> list[Path]:
    """The files that may read a variable: ``src/**/*.py`` and ``web/*.ts`` (not its subfolders,
    which hold the page, the tests and ``node_modules``)."""
    return [*sorted(src.rglob("*.py")), *sorted(web.glob("*.ts"))]


def names_quoted_in(names: list[str], files: list[Path]) -> set[str]:
    """R: the names that one of ``files`` holds as a quoted string."""
    sources = [path.read_text(encoding="utf-8") for path in files]
    return {
        name
        for name in names
        if any(f'"{name}"' in text or f"'{name}'" in text for text in sources)
    }


def test_the_example_file_and_the_source_folder_are_found():
    assert ENV_EXAMPLE.is_file()
    assert len(list(SRC.rglob("*.py"))) > 20
    assert {path.name for path in WEB.glob("*.ts")} >= {"playwright.config.ts", "vite.config.ts"}


def test_assigned_names_skips_comments_and_reads_export():
    text = "# ND_COMMENTED=1\nND_A=1\n  export ND_B=\nnot an assignment\nND_C = x\n"
    assert assigned_names(text) == ["ND_A", "ND_B", "ND_C"]


def test_the_worked_example(tmp_path):
    # F = {ND_TOKEN, ND_FAKE}; only ND_TOKEN is quoted in code, so F − R = [ND_FAKE].
    (tmp_path / "server.py").write_text(
        'import os\n\nTOKEN = os.environ.get("ND_TOKEN")  # ND_FAKE only in a comment\n',
        encoding="utf-8",
    )
    names = assigned_names("ND_TOKEN=\nND_FAKE=1\n")
    read = names_quoted_in(names, source_files(tmp_path, tmp_path / "web"))
    assert read == {"ND_TOKEN"}
    assert [name for name in names if name not in read] == ["ND_FAKE"]


def test_a_web_configuration_file_counts_as_a_reader_but_the_page_does_not(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "web" / "e2e").mkdir(parents=True)
    (tmp_path / "web" / "vite.config.ts").write_text('portFrom("ND_A", 1);\n', encoding="utf-8")
    (tmp_path / "web" / "e2e" / "x.ts").write_text('const b = "ND_B";\n', encoding="utf-8")
    files = source_files(tmp_path / "src", tmp_path / "web")
    assert names_quoted_in(["ND_A", "ND_B"], files) == {"ND_A"}


def test_every_variable_in_env_example_is_read_by_the_code():
    names = assigned_names(ENV_EXAMPLE.read_text(encoding="utf-8"))
    read = names_quoted_in(names, source_files(SRC, WEB))
    listed_but_never_read = [name for name in names if name not in read]
    assert listed_but_never_read == []
