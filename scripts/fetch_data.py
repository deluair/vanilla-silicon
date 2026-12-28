#!/usr/bin/env python3
"""Fetch and/or verify primary-source public option-chain datasets for vanilla-silicon.

Primary sources (zero mock data):
  1. CRAN `RND` v1.2 (`sp500.2013.06.24.rda`): Cboe S&P 500 (SPX) European option
     chain snapshot on 2013-06-24 (173 strikes -> 346 calls+puts, S0 = 1573.09,
     53 days to expiry; risk-free rate from FRED `DTB3 = 0.06%` on 2013-06-24
     bank-discount ACT/360 converted to ACT/365 continuous yield).
  2. Deribit Public API (`get_book_summary_by_currency`): live European coin-settled
     BTC and ETH option chains; `price_usd = mark_price_coin * underlying_price_usd`
     is the **forward-equivalent USD premium** for Black-76 IV normalization on the
     matched futures contract (`underlying_index`, distinct from Deribit's spot-index
     displayed USD value `mark_price_coin * index_price`).

By default (no flags or `--verify`), this script runs in READ-ONLY verification mode
and FAILS CLOSED if `data/manifest.json` is missing, has duplicate entries, contains
paths outside the repository, does not match the exact required file set, or any
pinned file has a missing file, size mismatch, SHA-256 mismatch, or CRLF endings.
Pass `--rebuild-spx` to re-derive `data/sp500_2013_06_24.csv` from the pinned local
`data/RND_1.2.tar.gz` without touching the pinned Deribit snapshot.
Pass `--fetch` only when intentionally downloading fresh snapshots from the network.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import pathlib
import sys
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"

CRAN_RND_URL = "https://cran.r-project.org/src/contrib/RND_1.2.tar.gz"
DERIBIT_BTC_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"
DERIBIT_ETH_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=ETH&kind=option"

SPX_SPOT = 1573.09
SPX_DAYS_TO_EXPIRY = 53.0
SPX_T = SPX_DAYS_TO_EXPIRY / 365.0
# Primary source: Federal Reserve Economic Data (FRED) series DTB3 (3-Month Treasury Bill
# Secondary Market Rate, Discount Basis, Percent, Daily) on 2013-06-24 = 0.06% (0.0006).
# Convert 91-day ACT/360 bank-discount quote to ACT/365 continuous yield:
#   P = 1 - d * (91 / 360),  r_cont = -(365 / 91) * ln(P) = 0.0006083794699427381.
SPX_DTB3_DISCOUNT = 0.0006
SPX_R = -(365.0 / 91.0) * math.log(1.0 - SPX_DTB3_DISCOUNT * (91.0 / 360.0))

REQUIRED_MANIFEST_FILES = frozenset(
    {
        "data/RND_1.2.tar.gz",
        "data/sp500_2013_06_24.csv",
        "data/deribit_btc_options.json",
        "data/deribit_eth_options.json",
        "data/deribit_options.csv",
        "data/oracle_reference.json",
        "data/benchmark_results.json",
    }
)

TEXT_SUFFIXES = {".csv", ".json", ".txt", ".md"}

MANIFEST_CITATIONS = (
    "Black, F., & Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. Journal of Political Economy, 81(3), 637-654.",
    "Merton, R. C. (1973). Theory of Rational Option Pricing. Bell Journal of Economics and Management Science, 4(1), 141-183.",
    "Black, F. (1976). The Pricing of Commodity Contracts. Journal of Financial Economics, 3(1-2), 167-179.",
    "Bachelier, L. (1900). Theorie de la speculation. Annales scientifiques de l'Ecole Normale Superieure, 17, 21-86.",
    "Jackel, P. (2015). Let's Be Rational. Wilmott, 2015(75), 40-53.",
    "Cody, W. J. (1969). Rational Chebyshev Approximations for the Error Function. Mathematics of Computation, 23(107), 631-637.",
    "Hamidieh, K. (2017). RND: Risk Neutral Density Extraction Package (CRAN v1.2, Cboe S&P 500 2013-06-24 snapshot).",
    "Board of Governors of the Federal Reserve System (US), 3-Month Treasury Bill Secondary Market Rate, Discount Basis [DTB3], retrieved from FRED (2013-06-24 = 0.06%).",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_deribit_expiry_utc(instrument_name: str) -> dt.datetime:
    """Parse Deribit instrument name like `BTC-15JAN27-48000-C` -> 08:00:00 UTC expiry."""
    parts = instrument_name.split("-")
    if len(parts) != 4:
        raise ValueError(f"Unexpected Deribit instrument name: {instrument_name}")
    expiry_date = dt.datetime.strptime(parts[1], "%d%b%y").replace(
        hour=8, minute=0, second=0, tzinfo=dt.UTC
    )
    return expiry_date


def _derive_spx_csv_from_tar(rnd_tar_bytes: bytes) -> tuple[bytes, int, int, int, float, float]:
    """Extract sp500.2013.06.24.rda from RND_1.2.tar.gz and produce clean LF-only CSV bytes."""
    import numpy as np
    import pandas as pd
    import rdata

    with tarfile.open(fileobj=io.BytesIO(rnd_tar_bytes), mode="r:gz") as tf:
        rda_bytes = tf.extractfile("RND/data/sp500.2013.06.24.rda").read()
    parsed = rdata.parser.parse_data(rda_bytes)
    spx_raw = rdata.conversion.convert(parsed)["sp500.2013.06.24"].copy()

    spx_raw["mid.c"] = 0.5 * (spx_raw["bid.c"] + spx_raw["ask.c"])
    spx_raw["mid.p"] = 0.5 * (spx_raw["bid.p"] + spx_raw["ask.p"])
    near_atm = spx_raw[(spx_raw["strike"] >= 1550.0) & (spx_raw["strike"] <= 1600.0)]
    f_imp_atm = float(
        np.median(near_atm["strike"] + np.exp(SPX_R * SPX_T) * (near_atm["mid.c"] - near_atm["mid.p"]))
    )
    q_imp = float(SPX_R - np.log(f_imp_atm / SPX_SPOT) / SPX_T)

    spx_rows: list[dict] = []
    for _, row in spx_raw.iterrows():
        k = float(row["strike"])
        for opt_type, is_call, bcol, acol, vcol, oicol in (
            ("C", 1.0, "bid.c", "ask.c", "vol.c", "openint.c"),
            ("P", -1.0, "bid.p", "ask.p", "vol.p", "openint.p"),
        ):
            bid = float(row[bcol])
            ask = float(row[acol])
            mid = 0.5 * (bid + ask)
            spx_rows.append(
                {
                    "symbol": "SPX",
                    "quote_date": "2013-06-24",
                    "option_type": opt_type,
                    "is_call": is_call,
                    "spot": SPX_SPOT,
                    "strike": k,
                    "maturity": SPX_T,
                    "rate": SPX_R,
                    "div_yield": q_imp,
                    "bid": bid,
                    "ask": ask,
                    "mid_price": mid,
                    "volume": int(row[vcol]),
                    "open_interest": int(row[oicol]),
                }
            )
    spx_df = pd.DataFrame(spx_rows)
    csv_bytes = spx_df.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")
    return csv_bytes, len(spx_raw), len(spx_df), len(spx_df.columns), f_imp_atm, q_imp


def verify_manifest(*, require_benchmark_json: bool = True) -> None:
    """Read-only verification of data/manifest.json. Fails closed on any anomaly."""
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: Missing manifest: {MANIFEST_PATH}", file=sys.stderr)
        sys.exit(1)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, list) or len(files) == 0:
        print("ERROR: Manifest `files` list is missing or empty.", file=sys.stderr)
        sys.exit(1)

    root_resolved = ROOT.resolve()
    seen: set[str] = set()

    for entry in files:
        if not isinstance(entry, dict):
            print(f"ERROR: Malformed manifest entry: {entry}", file=sys.stderr)
            sys.exit(1)
        rel = entry.get("file")
        if not rel or not isinstance(rel, str):
            print(f"ERROR: Invalid manifest entry: {entry}", file=sys.stderr)
            sys.exit(1)
        rel_path = pathlib.Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            print(f"ERROR: Unsafe path in manifest (absolute or traversal): {rel}", file=sys.stderr)
            sys.exit(1)
        if rel in seen:
            print(f"ERROR: Duplicate manifest entry: {rel}", file=sys.stderr)
            sys.exit(1)
        seen.add(rel)

        p = (ROOT / rel_path).resolve()
        if not p.is_relative_to(root_resolved):
            print(f"ERROR: Manifest path escapes repository root: {rel}", file=sys.stderr)
            sys.exit(1)
        if not p.is_file():
            print(f"ERROR: Missing pinned file: {rel}", file=sys.stderr)
            sys.exit(1)
        raw = p.read_bytes()
        if len(raw) != entry.get("size_bytes"):
            print(
                f"ERROR: Size mismatch for {rel}: got {len(raw)}, expected {entry.get('size_bytes')}",
                file=sys.stderr,
            )
            sys.exit(1)
        digest = sha256_bytes(raw)
        if digest != entry.get("sha256"):
            print(
                f"ERROR: SHA-256 mismatch for {rel}: got {digest}, expected {entry.get('sha256')}",
                file=sys.stderr,
            )
            sys.exit(1)
        if p.suffix.lower() in TEXT_SUFFIXES and b"\r\n" in raw:
            print(f"ERROR: CRLF line ending detected in text file {rel}", file=sys.stderr)
            sys.exit(1)

    expected = (
        REQUIRED_MANIFEST_FILES
        if require_benchmark_json
        else (REQUIRED_MANIFEST_FILES - {"data/benchmark_results.json"})
    )
    missing = sorted(expected - seen)
    extra = sorted(seen - REQUIRED_MANIFEST_FILES)
    if missing or extra:
        print(
            f"ERROR: Manifest coverage mismatch (missing={missing}, unexpected={extra})",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Verified all {len(files)} required pinned manifest SHA-256 receipts (read-only).")


def rebuild_spx_from_local_tar() -> None:
    """Re-derive sp500_2013_06_24.csv from local pinned data/RND_1.2.tar.gz and refresh manifest."""
    tar_path = DATA_DIR / "RND_1.2.tar.gz"
    if not tar_path.is_file():
        print(f"ERROR: Missing local {tar_path}", file=sys.stderr)
        sys.exit(1)
    rnd_tar_bytes = tar_path.read_bytes()
    spx_csv_bytes, n_strikes, n_contracts, n_cols, f_imp_atm, q_imp = _derive_spx_csv_from_tar(rnd_tar_bytes)
    (DATA_DIR / "sp500_2013_06_24.csv").write_bytes(spx_csv_bytes)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["spx_chain"] = {
        "source": "CRAN RND v1.2 (sp500.2013.06.24.rda, originally Cboe Delayed Quote Table)",
        "quote_date": "2013-06-24",
        "spot": SPX_SPOT,
        "days_to_expiry": SPX_DAYS_TO_EXPIRY,
        "maturity_years": SPX_T,
        "fred_dtb3_discount_rate": SPX_DTB3_DISCOUNT,
        "rate_convention": (
            "FRED DTB3 3-Month Treasury Bill Secondary Market Rate on 2013-06-24 = 0.06% (0.0006, "
            "ACT/360 bank-discount basis, 91-day bill) converted to ACT/365 continuous yield: "
            "r = -(365/91)*ln(1 - 0.0006*91/360) = 0.00060838."
        ),
        "rate": SPX_R,
        "atm_parity_forward": f_imp_atm,
        "atm_parity_div_yield": q_imp,
        "n_strikes": n_strikes,
        "n_contracts": n_contracts,
    }
    manifest["deribit_chains"]["settlement_note"] = (
        "Deribit BTC/ETH options are coin-settled (premiums quoted in BTC/ETH per 1 coin underlying). "
        "The `price_usd` column stores the forward-equivalent USD premium "
        "`mark_price_coin * underlying_price_usd` on the matched futures contract (`underlying_index`), "
        "which is the exact Black-76 normalization (r = 0) used by Deribit for IV; this is distinct "
        "from Deribit's displayed spot-index USD value `mark_price_coin * index_price`."
    )
    manifest["citations"] = list(MANIFEST_CITATIONS)
    for entry in manifest["files"]:
        if entry.get("file") == "data/sp500_2013_06_24.csv":
            entry["size_bytes"] = len(spx_csv_bytes)
            entry["sha256"] = sha256_bytes(spx_csv_bytes)
            entry["rows"] = n_contracts
            entry["columns"] = n_cols
        elif entry.get("file") == "data/deribit_options.csv":
            entry["description"] = (
                "Cleaned live Deribit BTC+ETH European options with forward-equivalent USD premiums "
                "(mark_price_coin * underlying_price_usd)"
            )
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Rebuilt data/sp500_2013_06_24.csv from pinned RND_1.2.tar.gz: "
        f"DTB3={SPX_DTB3_DISCOUNT:.4%}, r_cont={SPX_R:.8f}, F_atm={f_imp_atm:.6f}, q_imp={q_imp:.8f}"
    )


def fetch_and_pin() -> None:
    """Download CRAN RND + Deribit BTC/ETH snapshots, derive clean CSVs, and write manifest.json."""
    import pandas as pd

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    preserved_extra: list[dict] = []
    if MANIFEST_PATH.is_file():
        old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        managed = {
            "data/RND_1.2.tar.gz",
            "data/sp500_2013_06_24.csv",
            "data/deribit_btc_options.json",
            "data/deribit_eth_options.json",
            "data/deribit_options.csv",
        }
        preserved_extra = [e for e in old.get("files", []) if e.get("file") not in managed]

    # 1. Fetch CRAN RND_1.2.tar.gz
    req_cran = urllib.request.Request(CRAN_RND_URL, headers={"User-Agent": "vanilla-silicon/1.0"})
    with urllib.request.urlopen(req_cran, timeout=30) as resp:
        rnd_tar_bytes = resp.read()
    tar_path = DATA_DIR / "RND_1.2.tar.gz"
    tar_path.write_bytes(rnd_tar_bytes)

    spx_csv_bytes, n_strikes, n_contracts, n_cols, f_imp_atm, q_imp = _derive_spx_csv_from_tar(rnd_tar_bytes)
    (DATA_DIR / "sp500_2013_06_24.csv").write_bytes(spx_csv_bytes)

    # 2. Fetch live Deribit BTC & ETH options snapshots
    snapshot_utc = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    deribit_rows: list[dict] = []
    raw_deribit_info: dict[str, dict] = {}

    for ccy, url, fname in (
        ("BTC", DERIBIT_BTC_URL, "deribit_btc_options.json"),
        ("ETH", DERIBIT_ETH_URL, "deribit_eth_options.json"),
    ):
        req = urllib.request.Request(url, headers={"User-Agent": "vanilla-silicon/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_json_obj = json.loads(resp.read().decode("utf-8"))
        canonical_bytes = (json.dumps(raw_json_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
        (DATA_DIR / fname).write_bytes(canonical_bytes)

        records = raw_json_obj.get("result", [])
        raw_deribit_info[ccy] = {
            "url": url,
            "file": f"data/{fname}",
            "size_bytes": len(canonical_bytes),
            "sha256": sha256_bytes(canonical_bytes),
            "raw_count": len(records),
        }

        for rec in records:
            inst = rec.get("instrument_name")
            mark_coin = rec.get("mark_price")
            fwd_usd = rec.get("underlying_price")
            ts_ms = rec.get("creation_timestamp")
            mark_iv_pct = rec.get("mark_iv")
            if not inst or mark_coin is None or fwd_usd is None or ts_ms is None:
                continue
            parts = inst.split("-")
            if len(parts) != 4 or parts[3] not in ("C", "P"):
                continue
            strike = float(parts[2])
            is_call = 1.0 if parts[3] == "C" else -1.0
            expiry_utc = parse_deribit_expiry_utc(inst)
            created_utc = dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=dt.UTC)
            t_years = (expiry_utc - created_utc).total_seconds() / (365.0 * 86400.0)
            if t_years <= 1e-6 or fwd_usd <= 0.0 or strike <= 0.0 or mark_coin <= 0.0:
                continue
            # Forward-equivalent USD premium for Black-76 IV normalization: mark_price_coin * underlying_price_usd
            price_usd = float(mark_coin) * float(fwd_usd)
            rate = float(rec.get("interest_rate") or 0.0)
            deribit_rows.append(
                {
                    "currency": ccy,
                    "instrument_name": inst,
                    "option_type": parts[3],
                    "is_call": is_call,
                    "forward_usd": float(fwd_usd),
                    "strike_usd": strike,
                    "maturity": t_years,
                    "rate": rate,
                    "mark_price_coin": float(mark_coin),
                    "price_usd": price_usd,
                    "deribit_mark_iv_pct": float(mark_iv_pct) if mark_iv_pct is not None else float("nan"),
                    "open_interest": float(rec.get("open_interest") or 0.0),
                    "creation_timestamp_ms": int(ts_ms),
                    "expiry_utc": expiry_utc.isoformat(),
                }
            )

    deribit_df = pd.DataFrame(deribit_rows).sort_values(["currency", "maturity", "strike_usd", "option_type"])
    deribit_csv_bytes = deribit_df.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")
    (DATA_DIR / "deribit_options.csv").write_bytes(deribit_csv_bytes)

    files_list = [
        {
            "file": "data/RND_1.2.tar.gz",
            "size_bytes": len(rnd_tar_bytes),
            "sha256": sha256_bytes(rnd_tar_bytes),
            "source_url": CRAN_RND_URL,
            "description": "CRAN RND v1.2 source tarball containing Cboe SPX 2013-06-24 chain",
        },
        {
            "file": "data/sp500_2013_06_24.csv",
            "size_bytes": len(spx_csv_bytes),
            "sha256": sha256_bytes(spx_csv_bytes),
            "rows": n_contracts,
            "columns": n_cols,
            "description": "Derived Cboe S&P 500 option chain (173 strikes x calls+puts = 346 contracts)",
        },
        {
            "file": "data/deribit_btc_options.json",
            "size_bytes": raw_deribit_info["BTC"]["size_bytes"],
            "sha256": raw_deribit_info["BTC"]["sha256"],
            "source_url": DERIBIT_BTC_URL,
            "raw_count": raw_deribit_info["BTC"]["raw_count"],
            "snapshot_utc": snapshot_utc,
        },
        {
            "file": "data/deribit_eth_options.json",
            "size_bytes": raw_deribit_info["ETH"]["size_bytes"],
            "sha256": raw_deribit_info["ETH"]["sha256"],
            "source_url": DERIBIT_ETH_URL,
            "raw_count": raw_deribit_info["ETH"]["raw_count"],
            "snapshot_utc": snapshot_utc,
        },
        {
            "file": "data/deribit_options.csv",
            "size_bytes": len(deribit_csv_bytes),
            "sha256": sha256_bytes(deribit_csv_bytes),
            "rows": len(deribit_df),
            "columns": len(deribit_df.columns),
            "snapshot_utc": snapshot_utc,
            "description": (
                "Cleaned live Deribit BTC+ETH European options with forward-equivalent USD premiums "
                "(mark_price_coin * underlying_price_usd)"
            ),
        },
    ] + preserved_extra

    manifest = {
        "schema_version": 1,
        "snapshot_utc": snapshot_utc,
        "spx_chain": {
            "source": "CRAN RND v1.2 (sp500.2013.06.24.rda, originally Cboe Delayed Quote Table)",
            "quote_date": "2013-06-24",
            "spot": SPX_SPOT,
            "days_to_expiry": SPX_DAYS_TO_EXPIRY,
            "maturity_years": SPX_T,
            "fred_dtb3_discount_rate": SPX_DTB3_DISCOUNT,
            "rate_convention": (
                "FRED DTB3 3-Month Treasury Bill Secondary Market Rate on 2013-06-24 = 0.06% (0.0006, "
                "ACT/360 bank-discount basis, 91-day bill) converted to ACT/365 continuous yield: "
                "r = -(365/91)*ln(1 - 0.0006*91/360) = 0.00060838."
            ),
            "rate": SPX_R,
            "atm_parity_forward": f_imp_atm,
            "atm_parity_div_yield": q_imp,
            "n_strikes": n_strikes,
            "n_contracts": n_contracts,
        },
        "deribit_chains": {
            "snapshot_utc": snapshot_utc,
            "btc_contracts": int((deribit_df["currency"] == "BTC").sum()),
            "eth_contracts": int((deribit_df["currency"] == "ETH").sum()),
            "total_contracts": len(deribit_df),
            "settlement_note": (
                "Deribit BTC/ETH options are coin-settled (premiums quoted in BTC/ETH per 1 coin underlying). "
                "The `price_usd` column stores the forward-equivalent USD premium "
                "`mark_price_coin * underlying_price_usd` on the matched futures contract (`underlying_index`), "
                "which is the exact Black-76 normalization (r = 0) used by Deribit for IV; this is distinct "
                "from Deribit's displayed spot-index USD value `mark_price_coin * index_price`."
            ),
        },
        "citations": list(MANIFEST_CITATIONS),
        "files": files_list,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Fetched & pinned SPX ({n_contracts} contracts, q_imp={q_imp:.6f}) + "
        f"Deribit ({len(deribit_df)} contracts: BTC={manifest['deribit_chains']['btc_contracts']}, "
        f"ETH={manifest['deribit_chains']['eth_contracts']}) at {snapshot_utc}."
    )
    verify_manifest(require_benchmark_json=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify (default, read-only) or fetch primary-source SPX & Deribit option chains."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Read-only SHA-256 verification against data/manifest.json (default, fails closed).",
    )
    mode.add_argument(
        "--rebuild-spx",
        action="store_true",
        help="Re-derive data/sp500_2013_06_24.csv from local pinned data/RND_1.2.tar.gz.",
    )
    mode.add_argument(
        "--fetch",
        action="store_true",
        help="Download fresh snapshots from CRAN RND & Deribit API and update data/manifest.json.",
    )
    args = parser.parse_args()
    if args.fetch:
        fetch_and_pin()
    elif args.rebuild_spx:
        rebuild_spx_from_local_tar()
    else:
        verify_manifest()


if __name__ == "__main__":
    main()
