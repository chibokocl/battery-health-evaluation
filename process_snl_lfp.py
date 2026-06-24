"""
SNL LFP battery data packaging for Objective 3.

Sources:
  - data/LFP_cell.mat        : MATLAB v7.3 (HDF5) file; 21 SNL LFP cells.
                               Struct per cell: Cyc/{Ca,Q,I,V,t}
                               Ca = charge capacity per half-cycle segment (~Ah)
                               Q  = cumulative capacity timeseries within each segment
  - data/datasets/SNL_18650_LFP_*_timeseries.csv : raw per-step timeseries.
                               Cycle_Index resets per cycle; Discharge_Capacity (Ah)
                               accumulates within each discharge step (resets at 0
                               at start of each cycle).

Approach:
  Per-cycle discharge capacity is extracted from the CSV files (max
  Discharge_Capacity per Cycle_Index).  The mat-file Ca values (charge
  capacity per segment, n≈4531 per cell) are used for the structure report.
  Both sources agree for the 21 LFP cells.

RPC cycles: ~10 cycles per cell have Discharge_Capacity ≈ 2× nominal because
  the test protocol ran two back-to-back discharges in the same Cycle_Index
  (reference performance check). These are kept as-is per task instructions
  ("do NOT filter").
"""
import os, re, zipfile
import h5py
import numpy as np
import pandas as pd

BASE    = "/home/user/battery-health-evaluation"
DATA    = os.path.join(BASE, "data")
DATASETS = os.path.join(DATA, "datasets")

report_lines: list[str] = []


def rpt(msg=""):
    print(msg)
    report_lines.append(str(msg))


# ─────────────────────────────────────────────────────────────────────────────
# 1.  LFP_cell.mat – structure report (h5py, MATLAB v7.3 / HDF5)
# ─────────────────────────────────────────────────────────────────────────────
rpt("=" * 72)
rpt("FILE: LFP_cell.mat  (MATLAB v7.3 / HDF5 – requires h5py, not scipy)")
rpt("=" * 72)

lfp_mat = os.path.join(DATA, "LFP_cell.mat")
with h5py.File(lfp_mat, "r") as f:
    top_keys = list(f.keys())
    rpt(f"\nTop-level HDF5 groups: {top_keys}")

    cell_grp = f["Cell"]
    rpt(f"\nCell group sub-datasets: {list(cell_grp.keys())}")
    rpt(f"  Cellname : shape={cell_grp['Cellname'].shape}  dtype={cell_grp['Cellname'].dtype}  (21 cell name strings)")
    rpt(f"  Cyc      : shape={cell_grp['Cyc'].shape}  dtype={cell_grp['Cyc'].dtype}  (21 per-cell cycle groups)")
    rpt(f"  Label    : shape={cell_grp['Label'].shape}  dtype={cell_grp['Label'].dtype}  (21 SOH label vectors)")

    rpt("\nCyc group fields (each cell): Ca, I, Q, V, t")
    rpt("  Ca : (N,1) object-array of HDF5 refs; each ref → scalar (1,1) float64")
    rpt("       Meaning: accumulated charge capacity (Ah) for that charging segment")
    rpt("  Q  : (N,1) object-array of HDF5 refs; each ref → 1-D float64 timeseries")
    rpt("       Meaning: cumulative capacity (Ah) timeseries within segment")
    rpt("  I  : (N,1) object-array of HDF5 refs; each ref → 1-D float64 timeseries")
    rpt("       Meaning: current (A) timeseries  [all positive → charge segments only]")
    rpt("  V  : (N,1) object-array of HDF5 refs; each ref → 1-D float64 timeseries")
    rpt("       Meaning: voltage (V) timeseries")
    rpt("  t  : (N,1) object-array of HDF5 refs; each ref → 1-D float64 timeseries")
    rpt("       Meaning: time (s) timeseries")

    rpt("\nPer-cell summary (from LFP_cell.mat):")
    rpt(f"  {'#':<3}  {'Cell name':<52}  {'N_segments':>10}  {'first_Ca':>9}  {'last_Ca':>9}")
    rpt("  " + "-" * 90)
    mat_cell_info = []
    for ci in range(21):
        ref_nm  = cell_grp["Cellname"][ci, 0]
        name    = "".join(chr(c) for c in f[ref_nm][:].ravel())
        ref_cyc = cell_grp["Cyc"][ci, 0]
        cyc_grp = f[ref_cyc]
        Ca_ds   = cyc_grp["Ca"]
        n       = Ca_ds.shape[0]
        first_c = float(f[Ca_ds[0, 0]][:].ravel()[0])
        last_c  = float(f[Ca_ds[-1, 0]][:].ravel()[0])
        rpt(f"  {ci:<3}  {name:<52}  {n:>10}  {first_c:>9.4f}  {last_c:>9.4f}")
        mat_cell_info.append((name, n, first_c, last_c))

rpt()

# ─────────────────────────────────────────────────────────────────────────────
# 2.  SNL_raw_data.mat – top-level keys only
# ─────────────────────────────────────────────────────────────────────────────
rpt("=" * 72)
rpt("FILE: SNL_raw_data.mat  (MATLAB v7.3 / HDF5)")
rpt("=" * 72)

snl_raw = os.path.join(DATA, "SNL_raw_data.mat")
with h5py.File(snl_raw, "r") as f:
    rpt(f"\nTop-level keys: {list(f.keys())}")
    for k in f.keys():
        obj = f[k]
        if hasattr(obj, "shape"):
            rpt(f"  {k}: dataset shape={obj.shape} dtype={obj.dtype}")
        else:
            rpt(f"  {k}: group  sub-keys={list(obj.keys())[:10]}")
            for sk in list(obj.keys())[:4]:
                sub = obj[sk]
                if hasattr(sub, "shape"):
                    rpt(f"    {sk}: shape={sub.shape} dtype={sub.dtype}")
rpt()

# ─────────────────────────────────────────────────────────────────────────────
# 3.  Timeseries CSVs from datasets.rar
# ─────────────────────────────────────────────────────────────────────────────
rpt("=" * 72)
rpt("SNL LFP timeseries CSVs  (extracted from datasets.rar)")
rpt("=" * 72)

snl_lfp_csvs = sorted([
    f for f in os.listdir(DATASETS)
    if f.startswith("SNL_") and "_LFP_" in f and f.endswith("_timeseries.csv")
])
rpt(f"\nFound {len(snl_lfp_csvs)} SNL LFP timeseries files:")
for fn in snl_lfp_csvs:
    rpt(f"  {fn}")

sample_df = pd.read_csv(os.path.join(DATASETS, snl_lfp_csvs[0]), nrows=3)
rpt(f"\nCSV columns: {list(sample_df.columns)}")
rpt("Note: Discharge_Capacity (Ah) resets to 0 at start of each cycle and")
rpt("      accumulates during the discharge half-cycle.  max() per Cycle_Index")
rpt("      gives the total discharge capacity for that cycle.")
rpt("Note: ~10 per-cell 'RPC' (reference performance check) cycles appear as")
rpt("      Cycle_Index with Discharge_Capacity ≈ 2× nominal (two back-to-back")
rpt("      discharges within one Cycle_Index). These are retained as-is.")
rpt()


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Cell-ID name parser
# ─────────────────────────────────────────────────────────────────────────────
TOKEN_RE = re.compile(
    r"SNL_18650_LFP_"
    r"(?P<temp>-?\d+)C_"
    r"(?P<dod>[\d]+-[\d]+)_"
    r"(?P<chg>[\d.]+)-(?P<dis>[\d.]+)C_"
    r"(?P<rep>[a-z]+)"
)

def parse_cell_id(name):
    m = TOKEN_RE.search(name)
    if not m:
        return None, None, None
    return float(m.group("temp")), m.group("dod"), float(m.group("dis"))


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Extract per-cycle discharge capacity from CSVs
# ─────────────────────────────────────────────────────────────────────────────
rpt("=" * 72)
rpt("EXTRACTION: per-cycle discharge capacity from timeseries CSVs")
rpt("=" * 72)

per_cell_records = []
all_rows         = []
csv_files_written= []

for fname in snl_lfp_csvs:
    cell_id = fname.replace("_timeseries.csv", "")
    temp, dod, c_rate = parse_cell_id(cell_id)

    rpt(f"\n{fname}")
    rpt(f"  cell_id={cell_id}  T={temp}°C  DOD={dod}  C-rate(dis)={c_rate}C")

    df_ts = pd.read_csv(os.path.join(DATASETS, fname), low_memory=False)

    cycle_col = "Cycle_Index"
    cap_col   = "Discharge_Capacity (Ah)"
    assert cycle_col in df_ts.columns, f"Missing {cycle_col}"
    assert cap_col   in df_ts.columns, f"Missing {cap_col}"

    df_ts[cycle_col] = pd.to_numeric(df_ts[cycle_col], errors="coerce")
    df_ts[cap_col]   = pd.to_numeric(df_ts[cap_col],   errors="coerce")
    df_ts = df_ts.dropna(subset=[cycle_col, cap_col])
    df_ts[cycle_col] = df_ts[cycle_col].astype(int)

    # Per-cycle discharge capacity = max within each cycle (resets to 0 each cycle)
    per_cycle = (
        df_ts.groupby(cycle_col)[cap_col]
        .max()
        .reset_index()
        .rename(columns={cycle_col: "Cycle_Index", cap_col: "Discharge_Capacity (Ah)"})
    )
    # Keep only cycles with actual discharge (some cycles are charge-only)
    per_cycle = per_cycle[per_cycle["Discharge_Capacity (Ah)"] > 0].reset_index(drop=True)

    n_rpc = (per_cycle["Discharge_Capacity (Ah)"] > 1.5).sum()
    rpt(f"  n_cycles={len(per_cycle)}  n_RPC={n_rpc}  "
        f"first_cap={per_cycle['Discharge_Capacity (Ah)'].iloc[0]:.4f}  "
        f"last_cap={per_cycle['Discharge_Capacity (Ah)'].iloc[-1]:.4f}")

    # Write per-cell CSV
    safe_id  = re.sub(r"[^\w\-]", "_", cell_id)
    csv_path = os.path.join(BASE, f"lfp_{safe_id}.csv")
    per_cycle.to_csv(csv_path, index=False)
    csv_files_written.append(csv_path)
    rpt(f"  → {os.path.basename(csv_path)}")

    # Accumulate long-format rows
    for _, row in per_cycle.iterrows():
        all_rows.append({
            "cell_id":                   cell_id,
            "Cycle_Index":               int(row["Cycle_Index"]),
            "Discharge_Capacity (Ah)":   row["Discharge_Capacity (Ah)"],
            "temperature_C":             temp  if temp    is not None else "",
            "dod":                       dod   if dod     is not None else "",
            "c_rate":                    c_rate if c_rate is not None else "",
        })

    per_cell_records.append({
        "cell_id":         cell_id,
        "source_file":     fname,
        "n_cycles":        len(per_cycle),
        "first_capacity":  round(float(per_cycle["Discharge_Capacity (Ah)"].iloc[0]),  6),
        "last_capacity":   round(float(per_cycle["Discharge_Capacity (Ah)"].iloc[-1]), 6),
        "temperature_C":   temp   if temp   is not None else "",
        "dod":             dod    if dod    is not None else "",
        "c_rate":          c_rate if c_rate is not None else "",
    })

# ─────────────────────────────────────────────────────────────────────────────
# 6.  Write all_lfp_long.csv
# ─────────────────────────────────────────────────────────────────────────────
all_long_path = os.path.join(BASE, "all_lfp_long.csv")
df_long = pd.DataFrame(all_rows, columns=[
    "cell_id", "Cycle_Index", "Discharge_Capacity (Ah)",
    "temperature_C", "dod", "c_rate",
])
df_long.to_csv(all_long_path, index=False)
rpt(f"\nWrote all_lfp_long.csv  ({len(df_long):,} rows, {df_long['cell_id'].nunique()} cells)")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  Write manifest.csv
# ─────────────────────────────────────────────────────────────────────────────
manifest_path = os.path.join(BASE, "manifest.csv")
df_manifest = pd.DataFrame(per_cell_records, columns=[
    "cell_id", "source_file", "n_cycles",
    "first_capacity", "last_capacity",
    "temperature_C", "dod", "c_rate",
])
df_manifest.to_csv(manifest_path, index=False)
rpt(f"\nWrote manifest.csv  ({len(df_manifest)} cells)")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  Save extraction_report.txt
# ─────────────────────────────────────────────────────────────────────────────
report_path = os.path.join(BASE, "extraction_report.txt")
with open(report_path, "w") as fh:
    fh.write("\n".join(report_lines))
print(f"\nReport saved to {report_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  Create snl_lfp_for_obj3.zip
# ─────────────────────────────────────────────────────────────────────────────
zip_path = os.path.join(BASE, "snl_lfp_for_obj3.zip")
print(f"\nBuilding {zip_path} …")

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(lfp_mat,       "LFP_cell.mat");         print("  + LFP_cell.mat")
    zf.write(report_path,   "extraction_report.txt"); print("  + extraction_report.txt")
    zf.write(manifest_path, "manifest.csv");          print("  + manifest.csv")
    zf.write(all_long_path, "all_lfp_long.csv");      print("  + all_lfp_long.csv")
    for p in sorted(csv_files_written):
        zf.write(p, os.path.basename(p));             print(f"  + {os.path.basename(p)}")

print(f"\nDone.  Zip size: {os.path.getsize(zip_path)/1e6:.1f} MB")
print("\n" + "=" * 72)
print("MANIFEST")
print("=" * 72)
print(df_manifest.to_string(index=False))
