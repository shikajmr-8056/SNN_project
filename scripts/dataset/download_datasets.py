"""Download and verify verified public audio datasets (ESC-50 and DCASE 2020 Task 2).

Downloads into dataset/external/ (gitignored) with checksum verification and
preserves official LICENSE and metadata files.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import pathlib
import struct
import sys
import time
import zipfile
import zlib
import requests

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXTERNAL_DIR = PROJECT_ROOT / "dataset" / "external"

ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
SESA_URL = "https://zenodo.org/api/records/3519845/files/SESA.zip/content"
FSD50K_BASE_URL = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main"
US8K_CSV_URL = "https://huggingface.co/datasets/danavery/urbansound8K/resolve/main/UrbanSound8K.csv"
US8K_AUDIO_BASE_URL = "https://huggingface.co/datasets/MahiA/UrbanSound8K/resolve/main/audios"
DCASE_FILES = {
    "fan": {
        "filename": "dev_data_fan.zip",
        "url": "https://zenodo.org/api/records/3678171/files/dev_data_fan.zip/content",
        "md5": "649bdfc06263ae7a838963f43b6641e6",
    },
    "pump": {
        "filename": "dev_data_pump.zip",
        "url": "https://zenodo.org/api/records/3678171/files/dev_data_pump.zip/content",
        "md5": "90e7091ef722b7238a7f1009365779cd",
    },
}


def md5_file(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: pathlib.Path, expected_md5: str | None = None, max_retries: int = 12) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_md5 is None or md5_file(dest) == expected_md5:
            print(f"[SKIP] Already present and verified: {dest.name}")
            return
        print(f"[RETRY] Checksum mismatch for {dest.name}; re-downloading.")
        dest.unlink()

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[DOWNLOAD] {url} -> {dest.name}")
    last_pct = -10
    for attempt in range(1, max_retries + 1):
        existing = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, stream=True, timeout=60, headers=headers) as resp:
                if resp.status_code == 416 and existing > 0:
                    break
                resp.raise_for_status()
                is_resume = resp.status_code == 206 and existing > 0
                mode = "ab" if is_resume else "wb"
                downloaded = existing if is_resume else 0
                content_len = int(resp.headers.get("content-length", 0))
                total = (downloaded + content_len) if (is_resume and content_len > 0) else content_len
                if is_resume:
                    print(f"  [RESUME] {dest.name} from {downloaded / 1e6:.1f} MB (attempt {attempt})", flush=True)
                with open(tmp, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int((downloaded * 100) / total)
                            if pct >= last_pct + 10:
                                last_pct = pct
                                print(f"  {dest.name}: {pct}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)", flush=True)
                if total == 0 or downloaded >= total:
                    break
        except (requests.exceptions.RequestException, IOError) as exc:
            print(f"  [WARN] {dest.name} attempt {attempt}/{max_retries} interrupted: {exc}", flush=True)
            if attempt == max_retries:
                raise
            import time
            time.sleep(min(5 * attempt, 20))
    tmp.replace(dest)
    if expected_md5:
        actual = md5_file(dest)
        if actual != expected_md5:
            raise ValueError(f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {actual}")
        print(f"[VERIFIED] {dest.name} MD5={actual}")


def download_esc50() -> None:
    esc_dir = EXTERNAL_DIR / "esc50"
    zip_path = esc_dir / "ESC-50-master.zip"
    extract_marker = esc_dir / "ESC-50-master" / "meta" / "esc50.csv"
    if extract_marker.is_file():
        print("[SKIP] ESC-50 already extracted.")
        return
    download_file(ESC50_URL, zip_path)
    print("[EXTRACT] Extracting ESC-50 audio, meta, and LICENSE...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if (
                "/audio/" in member
                or "/meta/" in member
                or member.endswith(("LICENSE", "README.md"))
            ):
                zf.extract(member, esc_dir)
    print(f"[DONE] ESC-50 ready at {esc_dir / 'ESC-50-master'}")


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests (with retries)."""

    def __init__(self, url: str, max_retries: int = 5):
        self.url = url
        self.max_retries = max_retries
        self.sess = requests.Session()
        h = self.sess.head(url, allow_redirects=True, timeout=30)
        h.raise_for_status()
        self.size = int(h.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b) - 1, self.size - 1)
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self.sess.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=30,
                    allow_redirects=True,
                )
                r.raise_for_status()
                data = r.content
                n = len(data)
                b[:n] = data
                self.pos += n
                return n
            except requests.exceptions.RequestException:
                if attempt == self.max_retries:
                    raise
                time.sleep(attempt)
        return 0


def _extract_contiguous_run(
    sess: requests.Session,
    url: str,
    run_infos: list[zipfile.ZipInfo],
    dest_root: pathlib.Path,
    max_retries: int = 6,
) -> int:
    """Download one contiguous byte range covering run_infos and extract CRC-verified WAVs."""
    start_off = run_infos[0].header_offset
    last = run_infos[-1]
    # Local header is 30 + fname + extra (generous 512 bytes headroom)
    end_off = last.header_offset + 30 + len(last.filename.encode("utf-8")) + 512 + last.compress_size
    buf = b""
    for attempt in range(1, max_retries + 1):
        try:
            r = sess.get(url, headers={"Range": f"bytes={start_off}-{end_off}"}, timeout=120)
            r.raise_for_status()
            buf = r.content
            break
        except requests.exceptions.RequestException as exc:
            if attempt == max_retries:
                raise
            print(f"    [WARN] Range {start_off}-{end_off} retry {attempt}: {exc}", flush=True)
            time.sleep(min(attempt * 2, 10))

    extracted = 0
    for info in run_infos:
        rel = info.header_offset - start_off
        if buf[rel : rel + 4] != b"PK\x03\x04":
            raise ValueError(f"Bad local header signature for {info.filename}")
        fn_len, extra_len = struct.unpack("<HH", buf[rel + 26 : rel + 30])
        data_start = rel + 30 + fn_len + extra_len
        comp_bytes = buf[data_start : data_start + info.compress_size]
        if info.compress_type == zipfile.ZIP_STORED:
            raw = comp_bytes
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            raw = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
        else:
            raise ValueError(f"Unsupported ZIP compression {info.compress_type} for {info.filename}")
        if (zlib.crc32(raw) & 0xFFFFFFFF) != info.CRC:
            raise ValueError(f"CRC-32 mismatch for {info.filename}")
        target = dest_root / info.filename
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        extracted += 1
    return extracted


def download_dcase(machines: list[str], max_per_bucket: int = 30) -> None:
    dcase_dir = EXTERNAL_DIR / "dcase2020_task2"
    dcase_dir.mkdir(parents=True, exist_ok=True)
    for m in machines:
        spec = DCASE_FILES[m]
        machine_dir = dcase_dir / m
        if machine_dir.exists() and len(list(machine_dir.rglob("*.wav"))) >= max_per_bucket * 4:
            print(f"[SKIP] DCASE 2020 Task 2 ({m}) subset already extracted.", flush=True)
            continue
        print(f"[RANGE-EXTRACT] {spec['filename']} (up to {max_per_bucket} WAVs per bucket)...", flush=True)
        range_stream = HttpRangeFile(spec["url"])
        with zipfile.ZipFile(io.BufferedReader(range_stream, buffer_size=262144), "r") as zf:
            buckets: dict[tuple[str, str, str], list[zipfile.ZipInfo]] = defaultdict(list)
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if not info.filename.endswith(".wav"):
                    continue
                parts = pathlib.PurePosixPath(info.filename).parts
                if len(parts) != 3:
                    continue
                split_dir, fname = parts[1], parts[2]
                fparts = fname.replace(".wav", "").split("_")
                cond = fparts[0]
                mid = f"{fparts[1]}_{fparts[2]}" if len(fparts) >= 3 else "id_unknown"
                buckets[(split_dir, cond, mid)].append(info)

            selected = []
            for key in sorted(buckets):
                selected.extend(buckets[key][:max_per_bucket])
            selected.sort(key=lambda i: i.header_offset)

            # Coalesce adjacent entries into contiguous HTTP Range runs (< 256 KB gap)
            runs: list[list[zipfile.ZipInfo]] = []
            for info in selected:
                target = dcase_dir / info.filename
                if target.is_file():
                    continue
                if not runs:
                    runs.append([info])
                    continue
                prev = runs[-1][-1]
                prev_end = prev.header_offset + 512 + prev.compress_size
                if info.header_offset - prev_end < 262144 and (info.header_offset - runs[-1][0].header_offset) < 12 * 1024 * 1024:
                    runs[-1].append(info)
                else:
                    runs.append([info])

            print(f"  [{m}] Extracting {len(selected)} WAVs across {len(runs)} contiguous range requests...", flush=True)
            done = 0
            for r_idx, run_infos in enumerate(runs, 1):
                done += _extract_contiguous_run(range_stream.sess, spec["url"], run_infos, dcase_dir)
                print(f"  [{m}] Range {r_idx}/{len(runs)} complete ({done} extracted)", flush=True)
        print(f"[DONE] DCASE 2020 Task 2 ({m}) ready.", flush=True)


def _download_many(jobs: list[tuple[str, pathlib.Path]], max_workers: int = 8) -> int:
    pending = [(u, p) for u, p in jobs if not p.is_file()]
    if not pending:
        return 0
    done = 0

    def _fetch(job: tuple[str, pathlib.Path]) -> bool:
        url, dest = job
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                return True
            except requests.RequestException:
                if attempt == 3:
                    return False
                time.sleep(1.5 * (attempt + 1))
        return False

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch, j) for j in pending]
        for fut in as_completed(futs):
            if fut.result():
                done += 1
            if done and done % 100 == 0:
                print(f"  downloaded {done}/{len(pending)} WAVs...", flush=True)
    return done


def download_sesa() -> None:
    sesa_dir = EXTERNAL_DIR / "sesa"
    marker = sesa_dir / "SESA" / "SESA.txt"
    if marker.is_file():
        print("[SKIP] SESA already extracted.")
        return
    zip_path = sesa_dir / "SESA.zip"
    download_file(SESA_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(sesa_dir)
    print(f"[DONE] SESA ready at {sesa_dir / 'SESA'}")


def download_fsd50k_subset(
    max_alarm_dev: int = 250,
    max_alarm_eval: int = 40,
    max_bg_dev: int = 200,
    max_bg_eval: int = 100,
) -> None:
    """Download curated CC0/CC-BY/CC-BY-NC FSD50K PP-predominant alarm, siren, and everyday background WAVs."""
    base = EXTERNAL_DIR / "fsd50k"
    base.mkdir(parents=True, exist_ok=True)
    meta_files = [
        "LICENSE-DATASET.md",
        "labels/dev.csv",
        "labels/eval.csv",
        "labels/vocabulary.csv",
        "metadata/dev_clips_info_FSD50K.json",
        "metadata/eval_clips_info_FSD50K.json",
        "metadata/pp_pnp_ratings_FSD50K.json",
    ]
    for fn in meta_files:
        dest = base / fn
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(f"{FSD50K_BASE_URL}/{fn}", timeout=45)
            r.raise_for_status()
            dest.write_bytes(r.content)

    dev_info = json.loads((base / "metadata" / "dev_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    eval_info = json.loads((base / "metadata" / "eval_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    pp_ratings = json.loads((base / "metadata" / "pp_pnp_ratings_FSD50K.json").read_text(encoding="utf-8"))
    vocab = {r[1]: r[2].strip() for r in csv.reader((base / "labels" / "vocabulary.csv").read_text(encoding="utf-8").splitlines())}
    al_mid, si_mid = vocab["Alarm"], vocab["Siren"]

    allowed_lic_substr = ("zero/1.0", "/by/3.0", "/by/4.0", "/by-nc/")
    bg_allow = {
        "Speech", "Water", "Rain", "Wind", "Walk_and_footsteps", "Computer_keyboard",
        "Applause", "Traffic_noise_and_roadway_noise", "Mechanical_fan", "Engine",
        "Door", "Dog", "Bird", "Stream", "Ocean", "Crowd",
    }
    bg_block = {"Alarm", "Siren", "Bell", "Buzzer", "Telephone", "Beep", "Horn", "Music", "Gunshot", "Explosion"}

    selected_rows: list[dict] = []
    jobs: list[tuple[str, pathlib.Path]] = []

    for sp, info, a_cap, bg_cap in (("dev", dev_info, max_alarm_dev, max_bg_dev), ("eval", eval_info, max_alarm_eval, max_bg_eval)):
        with open(base / "labels" / f"{sp}.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        al_rows, si_rows, bg_rows = [], [], []
        up_counts_al: dict[str, int] = defaultdict(int)
        up_counts_bg: dict[str, int] = defaultdict(int)
        for r in rows:
            fn = r["fname"]
            lbls = set(r["labels"].split(","))
            cinfo = info.get(fn, {})
            lic = str(cinfo.get("license", ""))
            if not any(s in lic for s in allowed_lic_substr):
                continue
            uploader = str(cinfo.get("uploader") or fn)
            fn_pp = pp_ratings.get(fn, {})
            is_pp_siren = any(v == 1.0 for v in fn_pp.get(si_mid, []))
            is_pp_alarm = any(v == 1.0 for v in fn_pp.get(al_mid, []))
            if "Siren" in lbls and is_pp_siren:
                si_rows.append((r, uploader, lic, "siren"))
            elif "Alarm" in lbls and "Siren" not in lbls and "Music" not in lbls and is_pp_alarm and up_counts_al[uploader] < 2 and len(al_rows) < a_cap:
                up_counts_al[uploader] += 1
                al_rows.append((r, uploader, lic, "alarm"))
            elif (lbls & bg_allow) and not (lbls & bg_block) and up_counts_bg[uploader] < 2 and len(bg_rows) < bg_cap:
                up_counts_bg[uploader] += 1
                bg_rows.append((r, uploader, lic, "background"))

        for r, uploader, lic, proj_lbl in (si_rows + al_rows + bg_rows):
            fn = r["fname"]
            rel_wav = pathlib.Path("audio") / sp / f"{fn}.wav"
            dest = base / rel_wav
            jobs.append((f"{FSD50K_BASE_URL}/clips/{sp}/{fn}.wav", dest))
            selected_rows.append({
                "fname": fn,
                "split": sp,
                "fsd_split": r.get("split", sp),
                "labels": r["labels"],
                "project_label": proj_lbl,
                "uploader": uploader,
                "license": lic,
                "rel_wav": rel_wav.as_posix(),
            })

    got = _download_many(jobs, max_workers=8)
    with open(base / "selected_subset.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["fname", "split", "fsd_split", "labels", "project_label", "uploader", "license", "rel_wav"])
        w.writeheader()
        w.writerows(selected_rows)
    print(f"[DONE] FSD50K curated subset: {len(selected_rows)} clips selected ({got} newly downloaded).", flush=True)


def download_urbansound8k_subset(max_sirens: int = 450, max_bg: int = 300) -> None:
    """Download curated CC-BY-NC-4.0 UrbanSound8K siren and urban background WAVs preserving fold & fsID."""
    base = EXTERNAL_DIR / "urbansound8k"
    base.mkdir(parents=True, exist_ok=True)
    csv_path = base / "UrbanSound8K.csv"
    if not csv_path.is_file():
        r = requests.get(US8K_CSV_URL, timeout=30)
        r.raise_for_status()
        csv_path.write_bytes(r.content)

    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    # Balance across all 10 official folds while grouping by fsID
    sirens_by_fold: dict[str, list[dict]] = defaultdict(list)
    bg_by_fold_cls: dict[tuple[str, str], list[dict]] = defaultdict(list)
    bg_classes = ("air_conditioner", "engine_idling", "street_music", "dog_bark", "children_playing")
    for r in rows:
        if r["class"] == "siren":
            sirens_by_fold[r["fold"]].append(r)
        elif r["class"] in bg_classes:
            bg_by_fold_cls[(r["fold"], r["class"])].append(r)

    chosen: list[dict] = []
    per_fold_siren = max(1, max_sirens // 10)
    for f in sorted(sirens_by_fold, key=int):
        chosen.extend(sirens_by_fold[f][:per_fold_siren])

    per_bucket_bg = max(1, max_bg // (10 * len(bg_classes)))
    for k in sorted(bg_by_fold_cls):
        chosen.extend(bg_by_fold_cls[k][:per_bucket_bg])

    jobs = []
    for r in chosen:
        fold = f"fold{r['fold']}"
        fn = r["slice_file_name"]
        dest = base / "audio" / fold / fn
        jobs.append((f"{US8K_AUDIO_BASE_URL}/{fold}/{fn}", dest))

    got = _download_many(jobs, max_workers=8)
    with open(base / "selected_subset.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(chosen)
    print(f"[DONE] UrbanSound8K curated subset: {len(chosen)} clips selected ({got} newly downloaded).", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Download verified open datasets (ESC-50, SESA, FSD50K subset, UrbanSound8K subset, DCASE 2020 Task 2).")
    parser.add_argument("--skip-esc50", action="store_true")
    parser.add_argument("--skip-sesa", action="store_true")
    parser.add_argument("--skip-fsd50k", action="store_true")
    parser.add_argument("--skip-us8k", action="store_true")
    parser.add_argument("--machines", nargs="*", default=["fan", "pump"], choices=list(DCASE_FILES.keys()))
    parser.add_argument("--skip-dcase", action="store_true")
    parser.add_argument("--max-per-bucket", type=int, default=80)
    args = parser.parse_args()

    if not args.skip_esc50:
        download_esc50()
    if not args.skip_sesa:
        download_sesa()
    if not args.skip_fsd50k:
        download_fsd50k_subset()
    if not args.skip_us8k:
        download_urbansound8k_subset()
    if not args.skip_dcase and args.machines:
        download_dcase(args.machines, max_per_bucket=args.max_per_bucket)


if __name__ == "__main__":
    main()
