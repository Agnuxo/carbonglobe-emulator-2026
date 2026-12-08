"""Audit located official NPZ members and freshly prepared public test caches."""
from __future__ import annotations
import datetime as dt
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np

SOURCE = Path("D:/PROJECTS/.cognition/concursos-24h/nuevos-20261028/trabajo/ai-emulation/datos")
CACHE = Path("E:/ai-emulation-work")
AUDIT = Path("D:/PROJECTS/carbonglobe-emulator-2026/research/reproducibility_20261113/official_npz_audit_20261113")
PREPARED = Path("E:/ai-emulation-work/official_npz_audit_20261113/prepared")
PREPARER = AUDIT.parent / "prepare_official_data.py"
OFFICIAL_LIST = {
    "public/README.md": {"bytes": 2917, "creation_date": "2026-07-02 03:17:00.647000"},
    "public/sample_submission.csv": {"bytes": 4508571, "creation_date": "2026-07-02 03:17:00.862000"},
    "public/sites_ssp.csv": {"bytes": 35922, "creation_date": "2026-07-02 03:17:00.742000"},
    "public/test_ssp126.npz": {"bytes": 1613963852, "creation_date": "2026-07-02 03:17:28.527000"},
    "public/test_ssp585.npz": {"bytes": 1613963852, "creation_date": "2026-07-02 03:17:33.963000"},
}

def stream_digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()

def file_digest(path):
    with path.open("rb") as stream:
        return stream_digest(stream)

def main():
    report = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "Existing historical official archives; authenticated current file listing; new preparer outputs",
        "competition": "ieee-bigdata-cup-2026-ai-emulation-challenge",
        "official_listing_command": "C:/Python313/Scripts/kaggle.exe competitions files -c ieee-bigdata-cup-2026-ai-emulation-challenge -v",
        "official_listing_exit_code": 0,
        "official_file_listing": OFFICIAL_LIST,
        "fresh_npz_download_performed": False,
        "existing_files_overwritten": False,
        "gpu_used": False,
        "training_performed": False,
        "submission_uploaded": False,
        "preparer_sha256": file_digest(PREPARER),
        "numpy": np.__version__,
        "archives": {},
        "prepared_outputs": {},
    }
    for scenario in ("ssp126", "ssp585"):
        archive_path = SOURCE / f"test_{scenario}.npz"
        expected_size = OFFICIAL_LIST[f"public/test_{scenario}.npz"]["bytes"]
        if archive_path.stat().st_size != expected_size:
            raise RuntimeError(f"Archive size differs from the current official listing: {archive_path}")
        info = {"path": str(archive_path), "bytes": archive_path.stat().st_size,
                "sha256": file_digest(archive_path), "size_matches_current_official_listing": True, "members": {}}
        print(f"Hashed archive {scenario}", flush=True)
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if Path(member.filename).name not in ("test_x.npy", "test_y0.npy"):
                    raise RuntimeError(f"Unexpected archive member: {member.filename}")
                with archive.open(member) as stream:
                    member_hash = stream_digest(stream)
                cached = CACHE / f"{scenario}_{Path(member.filename).name}"
                cache_hash = file_digest(cached)
                record = {"bytes": member.file_size, "compressed_bytes": member.compress_size,
                          "compression_type": member.compress_type, "crc32": f"{member.CRC:08x}",
                          "sha256": member_hash, "cached_file": str(cached), "cached_sha256": cache_hash,
                          "member_equals_existing_cache_bytes": member_hash == cache_hash,
                          "zip_crc_verified_by_full_read": True}
                if member_hash != cache_hash:
                    raise RuntimeError(f"Official archive member differs from the existing extracted cache: {scenario}/{member.filename}")
                info["members"][member.filename] = record
                print(f"Member match {scenario}/{member.filename}: {member_hash}", flush=True)
        report["archives"][scenario] = info
        for name in (f"{scenario}_test_y0.npy", f"test_xann_{scenario}.npy"):
            fresh = PREPARED / name
            cached = CACHE / name
            fresh_hash, cached_hash = file_digest(fresh), file_digest(cached)
            array = np.load(fresh, mmap_mode="r", allow_pickle=False)
            item = {"file": str(fresh), "bytes": fresh.stat().st_size, "shape": list(array.shape),
                    "dtype": str(array.dtype), "sha256": fresh_hash, "cached_file": str(cached),
                    "cached_sha256": cached_hash, "byte_identical": fresh_hash == cached_hash}
            if fresh_hash != cached_hash:
                expected = np.load(cached, mmap_mode="r", allow_pickle=False)
                if expected.shape != array.shape or expected.dtype != array.dtype:
                    raise RuntimeError(f"Prepared array shape/dtype mismatch: {name}")
                error = 0.0
                for start in range(0, len(array), 400):
                    difference = array[start:start+400].astype(np.float64) - expected[start:start+400].astype(np.float64)
                    if not np.isfinite(difference).all():
                        raise RuntimeError(f"Nonfinite difference: {name}")
                    error = max(error, float(np.max(np.abs(difference))))
                item["maximum_absolute_array_difference"] = error
                item["array_identical"] = error == 0.0
            else:
                item["array_identical"] = True
                item["maximum_absolute_array_difference"] = 0.0
            report["prepared_outputs"][name] = item
            print(f"Prepared match {name}: bytes={item['byte_identical']} array={item['array_identical']}", flush=True)
            del array
    sample_source, sample_output = SOURCE / "sample_submission.csv", PREPARED / "sample_submission.csv"
    sample_hash, output_hash = file_digest(sample_source), file_digest(sample_output)
    if sample_hash != output_hash:
        raise RuntimeError("The preparer changed the sample submission bytes")
    report["prepared_outputs"]["sample_submission.csv"] = {
        "file": str(sample_output), "bytes": sample_output.stat().st_size, "sha256": output_hash,
        "source_sha256": sample_hash, "byte_identical": True}
    report["all_member_cache_hashes_match"] = True
    report["all_prepared_arrays_byte_identical"] = all(item["byte_identical"] for item in report["prepared_outputs"].values())
    report["all_prepared_arrays_identical"] = all(item.get("array_identical", True) for item in report["prepared_outputs"].values())
    report["status"] = "PASS" if report["all_prepared_arrays_identical"] else "FAIL"
    report["official_remote_checksum_limitation"] = (
        "The authenticated listing supplies current names, sizes, and dates. The local archive hashes are measured here; "
        "this report does not claim a remote official SHA-256 unless one is separately obtained.")
    destination = AUDIT / "npz_to_cache_audit.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "member_hashes_match": True,
                      "prepared_arrays_byte_identical": report["all_prepared_arrays_byte_identical"],
                      "report": str(destination)}, indent=2), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
