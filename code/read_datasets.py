"""Low-level NetCDF disk I/O boundary for ERA5 meteorology, EAC4 PM2.5, and lsm.nc.

See docs/project-report.md (Section 3.1 & 5.2) for the on-disk file layout
and coordinate conventions (241x480 global 0.75-degree grid, 3-hourly steps).
"""

from pathlib import Path
import xarray as xr
import pandas as pd

# Resolve the repository root relative to this file (code/read_datasets.py -> project root)
# so data paths work regardless of the caller's current working directory.
ROOT = Path(__file__).resolve().parents[1]
ERA5_DIR = ROOT / "data" / "era5_3h_0p75"
EAC4_DIR = ROOT / "data" / "eac4_pm2p5"


class DataSet:
    """Opens monthly ERA5/EAC4 NetCDF-4 cubes and the static land-sea mask."""

    def __init__(self, Year: int, Month: int):
        self.Year = Year
        self.Month = Month

    def read_EAC4(self):
        # Zero-pad year and month (e.g., 2022, 1 -> pm2p5_202201.nc).
        path = EAC4_DIR / f"pm2p5_{self.Year:04d}{self.Month:02d}.nc"
        if not path.exists():
            raise FileNotFoundError(path)
        # xr.open_dataset is lazy: it reads metadata/coordinates without loading arrays into RAM yet.
        return xr.open_dataset(path)

    def read_ERA5(self):
        path = ERA5_DIR / f"era5_3h_0p75_{self.Year:04d}{self.Month:02d}.nc"
        if not path.exists():
            raise FileNotFoundError(path)
        return xr.open_dataset(path)

    def read_lsm(self):
        # Static land-sea mask (241 x 480, values in [0, 1] from ocean to land).
        path = ROOT / "data" / "lsm.nc"
        if not path.exists():
            raise FileNotFoundError(path)
        return xr.open_dataset(path)

    def get_ERA5_data(self, feature=("u10", "v10", "t2m", "d2m", "blh", "tp", "ssrd")):
        """
        Load selected ERA5 variables.

        u10   : 10 m eastward wind component
        v10   : 10 m northward wind component
        t2m   : 2 m air temperature
        d2m   : 2 m dewpoint temperature
        blh   : Boundary layer height
        tp    : Total precipitation
        ssrd  : Surface solar radiation downwards
        """

        ds = self.read_ERA5()
        try:
            # .load() materializes only the requested variables into memory so the
            # underlying NetCDF file handle can be closed immediately in `finally`.
            return ds[list(feature)].load()
        finally:
            ds.close()

    def get_EAC4_data(self, feature=("pm2p5",)):
        """
        Load PM2.5 data.

        pm2p5 : PM2.5 concentration
        """

        ds = self.read_EAC4()
        try:
            return ds[list(feature)].load()
        finally:
            ds.close()

    def get_lsm_data(self, feature=("lsm",)):
        """Load the static land-sea mask variable into memory and close the file."""
        ds = self.read_lsm()
        try:
            return ds[list(feature)].load()
        finally:
            ds.close()


if __name__ == "__main__":
    # Quick smoke check: merge one month of ERA5 + EAC4 and preview the tabular schema.
    ds = DataSet(2022, 1)
    era5_data = ds.get_ERA5_data(
        feature=("u10", "v10", "t2m", "d2m", "blh", "tp", "ssrd")
    )
    eac4_data = ds.get_EAC4_data(feature=("pm2p5",))
    table = xr.merge([era5_data, eac4_data]).to_dataframe()
    print(table.head(5))
