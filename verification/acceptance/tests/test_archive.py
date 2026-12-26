import gzip

from verification.acceptance.adapters.jsonl_reader import JsonlReportReader

from .fixtures import make_config, make_ready, make_sample, write_jsonl


def test_compressed_reports_keep_all_samples_and_validate_checksum(tmp_path):
    original = write_jsonl(tmp_path / "raw.jsonl", [make_config(), make_ready(), make_sample()])
    archive = tmp_path / "raw.jsonl.gz"
    archive.write_bytes(gzip.compress(original.read_bytes(), mtime=0))
    reader = JsonlReportReader()
    result = reader.read(archive, max_record_bytes=8192)
    assert len(result.samples) == 1 and not result.issues
    assert reader.read(archive, max_record_bytes=48).issues
    archive.write_bytes(archive.read_bytes()[:-2])
    assert reader.read(archive, max_record_bytes=8192).issues


def test_instrumented_profiles_are_not_throughput_evidence(tmp_path):
    record = make_config()
    record["instrumentation"] = "profile"
    path = write_jsonl(tmp_path / "diagnostic.jsonl", [record, make_ready(), make_sample()])
    result = JsonlReportReader().read(path, max_record_bytes=8192)
    assert any(e.severity == "reject" and e.code == "instrumented_binary" for e in result.issues)


def test_step_profiler_is_rejected_even_in_records_without_a_diagnostic_tag(tmp_path):
    record = make_config()
    record["plan"]["trace_steps"] = True
    report = write_jsonl(tmp_path / "steps.jsonl", [record, make_ready(), make_sample()])
    result = JsonlReportReader().read(report, max_record_bytes=8192)
    assert any(e.severity == "reject" and e.code == "instrumented_binary" for e in result.issues)


def test_old_loan_reordering_runs_cannot_be_promoted_to_speed_evidence(tmp_path):
    record = make_config()
    record["plan"]["experiments"] = ["loan-recent-16"]
    report = write_jsonl(tmp_path / "order.jsonl", [record, make_ready(), make_sample()])
    result = JsonlReportReader().read(report, max_record_bytes=8192)
    assert any(e.severity == "reject" and e.code == "instrumented_binary" for e in result.issues)
