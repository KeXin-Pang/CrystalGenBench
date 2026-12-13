"""Cross-check the paper tables, static site and source archive."""

import csv
import hashlib
import json
from pathlib import Path
import runpy

import pytest

from crystalgenbench.audit import audit_results, audit_distribution

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source-data"
SITE = ROOT / "website" / "dist" / "data"
RESULTS = SITE / "crystalgenbench-results.csv"


def test_public_scores_and_site():
    data = (SITE / "benchmark-data.js").read_text(encoding="utf-8")
    data = json.loads(data.removeprefix("window.CRYSTALGENBENCH = ").strip().removesuffix(";"))
    assert hashlib.sha256(RESULTS.read_bytes()).hexdigest() == data["source_sha256"]["results"]
    audit = audit_results(RESULTS)
    assert audit["requests"] == 133120
    assert audit["methods"] == 13
    for row, web in zip(audit["leaderboard"], data["methods"], strict=True):
        assert row["method"] == web["name"]
        assert row["YESID"] == pytest.approx(web["YESID"])
    assert audit_distribution(SITE / "crystoria-distributions.csv")["all"] == 1288374


def test_modified_archive_is_rejected(tmp_path):
    export = runpy.run_path(str(ROOT / "website/tools/export_results.py"))["export"]
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"unexpected contents")
    destination = tmp_path / "export"
    with pytest.raises(ValueError, match="does not match"):
        export(archive, destination)
    assert not destination.exists()


def test_original_release_header(tmp_path):
    original = tmp_path / "results.csv"
    original.write_text(RESULTS.read_text().replace("YESID", "YIDSE"))
    assert audit_results(original) == audit_results(RESULTS)


def test_conflicting_scores(tmp_path):
    bad = tmp_path / "conflict.csv"
    with RESULTS.open() as stream:
        rows = list(csv.DictReader(stream))
    with bad.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0], "YIDSE"])
        writer.writeheader()
        writer.writerows({**row, "YIDSE": 0} for row in rows)
    with pytest.raises(ValueError, match="legacy score"):
        audit_results(bad)


def test_source_files():
    provenance = json.loads((ROOT / "source-provenance.json").read_text())
    for line in (SOURCE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert provenance["source_data"][name] == digest
    for module in provenance["evaluation_source"]:
        assert hashlib.sha256((ROOT / module["path"]).read_bytes()).hexdigest() == module["sha256"]


def test_distribution_export(tmp_path):
    controls = runpy.run_path(str(ROOT / "website/tools/export_results.py"))
    controls["build_distributions"](SITE / "crystoria-distributions.csv", tmp_path)
    for filename in ("crystoria-distributions.csv", "crystoria-distributions.js"):
        assert (tmp_path / filename).read_bytes() == (SITE / filename).read_bytes()


def test_missing_distribution_bins(tmp_path):
    controls = runpy.run_path(str(ROOT / "website/tools/export_results.py"))
    path = tmp_path / "incomplete.csv"
    lines = (SITE / "crystoria-distributions.csv").read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError):
        controls["build_distributions"](path, tmp_path / "export")
    assert not (tmp_path / "export").exists()
