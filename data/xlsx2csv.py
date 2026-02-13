
import argparse
from pathlib import Path

import pandas as pd


def convert_xlsx_to_csv(xlsx_path: Path, sheet_names=None, out_dir: Path | None = None):
    """Convert each sheet in *xlsx_path* to CSV (optionally just *sheet_names*)."""
    if not xlsx_path.exists():
        raise FileNotFoundError(xlsx_path)

    out_dir = out_dir or xlsx_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # If sheet_names=None, pandas loads every sheet into a dict of DataFrames
    frames = pd.read_excel(xlsx_path, sheet_name=sheet_names, engine="openpyxl")

    # When a single sheet is requested, `frames` is a DataFrame, not dict
    frames_dict = (
        {sheet_names: frames} if isinstance(frames, pd.DataFrame) else frames
    )

    for sheet, df in frames_dict.items():
        csv_path = out_dir / f"{xlsx_path.stem}_{sheet}.csv"
        df.to_csv(csv_path, index=False)
        print(f"✓  {sheet!r:20s} → {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert .xlsx → .csv")
    parser.add_argument("xlsx", default='/home/a/PycharmProjects/crpc/data/data.xlsx',type=Path, help="Excel workbook to convert")
    parser.add_argument(
        "--sheets",
        nargs="+",
        metavar="SHEET",
        help="Only convert these sheet names (default = all)",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        help="Directory for CSV output (default = same as workbook)",
    )
    args = parser.parse_args()
    convert_xlsx_to_csv(args.xlsx, args.sheets, args.out_dir)


if __name__ == "__main__":
    main()
