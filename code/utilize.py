"""Preprocessing, unit conversion, and PyTorch dataset wrappers for ERA5/EAC4.

Converts raw NetCDF fields into float32 CPU tensors with consistent physical
units (μg/m³ for PM2.5, W/m² for solar flux, m/s for wind) and north-to-south
latitude ordering (+90° down to -90°) expected by EarthGrid in model.py.
See docs/theory-cxb.md (Section 3.1) and docs/project-report.md (Section 5.2).
"""

import numpy as np
import xarray as xr
import torch
import torch.nn as nn

from read_datasets import DataSet

# 3-hourly reanalysis interval in seconds (Δt = 3 h = 10,800 s).
DT = 10800.0


def as_tensor(value):
    """Sanitize non-finite entries to 0 and return a contiguous float32 CPU tensor."""
    if torch.is_tensor(value):
        return value.detach().to(dtype=torch.float32).contiguous()
    # Unwrap xarray DataArray objects to their underlying NumPy array.
    if hasattr(value, "values") and not callable(getattr(value, "values")):
        value = value.values
    # Replace NaN / ±Inf with 0.0 so a single missing cell cannot poison PDE fluxes.
    array = np.nan_to_num(np.asarray(value), nan=0.0, posinf=0.0, neginf=0.0)
    # float32 keeps multi-month time series compact in CPU RAM; spatial geometry uses float64.
    return torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32)


def pm2p5_ug(pm2p5):
    """Convert EAC4 PM2.5 from kg/m³ to μg/m³ (× 10^9), clamping negatives to 0."""
    # EAC4 stores kg/m³. The source network uses μg/m³.
    return as_tensor(pm2p5).clamp_min(0) * 1e9


def ssrd_wm2(ssrd):
    """Convert 3-hour accumulated solar radiation (J/m²) to mean flux (W/m²)."""
    # ERA5 ssrd is joules per square metre over 3 hours.
    return as_tensor(ssrd).clamp_min(0) / DT


def wind_speed(u, v):
    """Compute scalar horizontal wind speed √(u² + v²) without overflow/underflow."""
    # Scalar wind speed from the eastward and northward components.
    return torch.hypot(as_tensor(u), as_tensor(v))


def land_mask():
    """Load the static (241, 480) land-sea mask aligned north-to-south."""
    # Static land-sea mask, 1 on land and 0 on sea. Same grid as ERA5.
    # Year/Month args are unused by read_lsm() because lsm.nc is time-invariant.
    opened = DataSet(2000, 1).get_lsm_data()
    try:
        lsm = opened
        # Flip ascending (-90° -> +90°) latitude arrays so index 0 is always the North Pole.
        if float(opened.latitude[0]) < float(opened.latitude[-1]):
            lsm = opened.isel(latitude=slice(None, None, -1))
        return as_tensor(lsm["lsm"])
    finally:
        opened.close()


def source_inputs(pm2p5, blh, t2m, d2m, ssrd):
    """Standardize units for PM2.5 and meteorological scalar fields."""
    return (
        pm2p5_ug(pm2p5),
        as_tensor(blh),
        as_tensor(t2m),
        as_tensor(d2m),
        ssrd_wm2(ssrd),
    )


def iter_months(start_year, start_month, end_year, end_month):
    """Yield inclusive (year, month) pairs, handling year-end rollovers."""
    if not 1 <= start_month <= 12 or not 1 <= end_month <= 12:
        raise ValueError("month must be from 1 to 12")
    # Convert (year, month) to a monotonic month index to validate ordering cleanly.
    start = start_year * 12 + start_month
    end = end_year * 12 + end_month
    if start > end:
        raise ValueError("start is after end")
    year, month = start_year, start_month
    while year * 12 + month <= end:
        yield year, month
        month += 1
        if month == 13:
            year += 1
            month = 1


def load_range(start_year, start_month, end_year, end_month):
    """Load and concatenate monthly ERA5/EAC4 tensors over [start, end] plus lsm.

    Returns a 9-tuple:
        (pm2p5, u, v, wind, blh, t2m, d2m, ssrd) of shape (N_frames, 241, 480),
        and static lsm of shape (241, 480).
    """
    pm2p5, u, v, wind, blh, t2m, d2m, ssrd = [], [], [], [], [], [], [], []
    for year, month in iter_months(start_year, start_month, end_year, end_month):
        ds = DataSet(year, month)
        era = ds.get_ERA5_data(feature=("u10", "v10", "t2m", "d2m", "blh", "ssrd"))
        eac = ds.get_EAC4_data(feature=("pm2p5",))
        # Ensure both datasets run north-to-south (+90° down to -90°).
        if float(era.latitude[0]) < float(era.latitude[-1]):
            era = era.isel(latitude=slice(None, None, -1))
        if float(eac.latitude[0]) < float(eac.latitude[-1]):
            eac = eac.isel(latitude=slice(None, None, -1))
        if era.sizes["time"] != eac.sizes["time"]:
            raise ValueError(f"{year}-{month:02d} ERA5 and EAC4 time lengths differ")
        c, h, t, d, s = source_inputs(
            eac["pm2p5"], era["blh"], era["t2m"], era["d2m"], era["ssrd"]
        )
        pm2p5.append(c)
        uu = as_tensor(era["u10"])
        vv = as_tensor(era["v10"])
        u.append(uu)
        v.append(vv)
        wind.append(wind_speed(uu, vv))
        blh.append(h)
        t2m.append(t)
        d2m.append(d)
        ssrd.append(s)
    # Concatenate monthly chunks along the time axis (dim=0) into 3D (N, 241, 480) tensors.
    series = tuple(
        torch.cat(part, dim=0) for part in (pm2p5, u, v, wind, blh, t2m, d2m, ssrd)
    )
    return (*series, land_mask())


class train_datasets(nn.Module):
    """Holds multi-month forcing/state tensors in CPU RAM and exposes (t -> t+1) pairs."""

    def __init__(self, start_year, start_month, end_year, end_month):
        super().__init__()
        (
            self.pm2p5,
            self.u,
            self.v,
            self.wind,
            self.blh,
            self.t2m,
            self.d2m,
            self.ssrd,
            self.lsm,
        ) = load_range(start_year, start_month, end_year, end_month)

    def __len__(self):
        # N frames yield N - 1 consecutive (input at t, target at t + 1) pairs.
        return self.pm2p5.shape[0] - 1

    def __getitem__(self, t):
        t = int(t)
        if t < 0 or t >= len(self):
            raise IndexError(t)
        inputs = (
            self.pm2p5[t],
            self.u[t],
            self.v[t],
            self.wind[t],
            self.blh[t],
            self.t2m[t],
            self.d2m[t],
            self.ssrd[t],
            self.lsm,
        )
        return inputs, self.pm2p5[t + 1]

    def forward(self):
        """Return the full 9-tensor tuple for unpacking into Model(*data())."""
        return (
            self.pm2p5,
            self.u,
            self.v,
            self.wind,
            self.blh,
            self.t2m,
            self.d2m,
            self.ssrd,
            self.lsm,
        )


class test_datasets(train_datasets):
    """Semantic alias of train_datasets for held-out evaluation splits."""

    def __init__(self, start_year, start_month, end_year, end_month):
        super().__init__(start_year, start_month, end_year, end_month)
