from __future__ import annotations

from datetime import date
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.downscale_headwater_option_a import (
    CFNetCDF4Writer,
    HW_COL_START,
    HW_COL_STOP,
    HW_ROW_START,
    HW_ROW_STOP,
    QUANTILES,
    arm_to_horizon,
    calendar_index,
    cosine_area_weights,
    member_first_basin_stats,
    mirror_batch,
    rasterize_geojson_mask,
    read_nc_variable,
    regrid_bilinear_2d,
    synthesize_option_a_inputs,
    target_window_dates,
    window_climatology,
)


ROOT = Path(__file__).resolve().parents[1]


class TestHeadwaterOptionA(unittest.TestCase):
    def test_calendar_index_leap_alignment(self) -> None:
        # Mar 1 must map to the identical calendar slot in both leap and non-leap years.
        self.assertEqual(calendar_index(date(2019, 3, 1)), calendar_index(date(2020, 3, 1)))
        self.assertEqual(calendar_index(date(2019, 12, 31)), calendar_index(date(2020, 12, 31)))
        self.assertEqual(calendar_index(date(2020, 2, 29)), 59)
        self.assertEqual(calendar_index(date(2020, 3, 1)), 60)

    def test_target_window_lengths(self) -> None:
        d28 = target_window_dates("2020-02-15", 15, 28)
        d44 = target_window_dates("2020-02-15", 15, 44)
        self.assertEqual(len(d28), 14)
        self.assertEqual(len(d44), 30)
        self.assertEqual(d28[0], date(2020, 3, 1))
        self.assertEqual(d28[-1], date(2020, 3, 14))
        self.assertEqual(arm_to_horizon("d15_28_e3sm_ft"), "d15_28")
        self.assertEqual(arm_to_horizon("d15_44_era5_ctrl"), "d15_44")

    def test_window_climatology_averaging(self) -> None:
        clim = np.zeros((3, 366, 2, 2), dtype=np.float32)
        for i in range(366):
            clim[0, i] = float(i)
            clim[1, i] = float(i + 10)
            clim[2, i] = 2.0
        dates = target_window_dates("2020-02-15", 15, 28)  # Mar 1..14 -> indices 60..73
        w = window_climatology(clim, dates)
        self.assertAlmostEqual(float(w[0, 0, 0]), 66.5, places=5)
        self.assertAlmostEqual(float(w[1, 0, 0]), 76.5, places=5)
        self.assertAlmostEqual(float(w[2, 0, 0]), 2.0, places=5)

    def test_bilinear_regrid_exact_on_linear_field(self) -> None:
        src_lat = np.arange(20.5, 52.0, 1.0)
        src_lon = np.arange(255.0, 295.0, 1.0)
        dst_lat = np.arange(21.4792, 50.5, 1.0)
        dst_lon = np.arange(255.4792, 294.0, 1.0)
        # f(lat, lon) = 2*lat - 0.5*lon + 10
        gx, gy = np.meshgrid(src_lon, src_lat)
        field = (2.0 * gy - 0.5 * gx + 10.0).astype(np.float32)
        batch = np.stack([field, field + 5.0], axis=0)
        interp = regrid_bilinear_2d(batch, src_lat, src_lon, dst_lat, dst_lon)
        dx, dy = np.meshgrid(dst_lon, dst_lat)
        expected = (2.0 * dy - 0.5 * dx + 10.0).astype(np.float32)
        np.testing.assert_allclose(interp[0], expected, atol=1e-4)
        np.testing.assert_allclose(interp[1], expected + 5.0, atol=1e-4)

    def test_option_a_synthesis_preserves_dtr_and_nonnegative_prcp(self) -> None:
        h, w = 4, 5
        clim = np.zeros((3, h, w), dtype=np.float32)
        clim[0] = 5.0   # tmin
        clim[1] = 17.0  # tmax -> DTR = 12 C
        clim[2] = 3.0   # prcp mm/day
        anom_t = np.array([[[2.0]], [[-3.0]]], dtype=np.float32) * np.ones((2, h, w), dtype=np.float32)
        anom_p = np.array([[[14.0]], [[-70.0]]], dtype=np.float32) * np.ones((2, h, w), dtype=np.float32)
        refs_p = np.full((h, w), 42.0, dtype=np.float32)

        out = synthesize_option_a_inputs(clim, anom_t, anom_p, refs_p, window_days=14, precip_mode="daymet_anom")
        self.assertEqual(out.shape, (2, 3, h, w))
        # DTR preserved and mean shifted exactly by anom_t
        np.testing.assert_allclose(out[:, 1] - out[:, 0], 12.0, atol=1e-5)
        np.testing.assert_allclose(0.5 * (out[:, 0] + out[:, 1]), 11.0 + anom_t, atol=1e-5)
        # Member 0: 3.0 + 14/14 = 4.0; Member 1: max(0, 3.0 - 70/14) = 0.0
        np.testing.assert_allclose(out[0, 2], 4.0, atol=1e-5)
        np.testing.assert_allclose(out[1, 2], 0.0, atol=1e-5)

        out_ratio = synthesize_option_a_inputs(clim, anom_t, anom_p, refs_p, window_days=14, precip_mode="daymet_ratio")
        np.testing.assert_allclose(out_ratio[0, 2], 3.0 * (56.0 / 42.0), atol=1e-5)
        np.testing.assert_allclose(out_ratio[1, 2], 0.0, atol=1e-5)

        out_dir = synthesize_option_a_inputs(clim, anom_t, anom_p, refs_p, window_days=14, precip_mode="headwater_direct")
        np.testing.assert_allclose(out_dir[0, 2], 56.0 / 14.0, atol=1e-5)
        np.testing.assert_allclose(out_dir[1, 2], 0.0, atol=1e-5)

    def test_subdomain_multiples_of_eight_and_mirror(self) -> None:
        self.assertEqual((HW_ROW_STOP - HW_ROW_START) % 8, 0)
        self.assertEqual((HW_COL_STOP - HW_COL_START) % 8, 0)
        arr = np.arange(2 * 3 * 32 * 40, dtype=np.float32).reshape(2, 3, 32, 40)
        padded = mirror_batch(arr, 8)
        self.assertEqual(padded.shape, (2, 3, 48, 56))
        np.testing.assert_array_equal(padded[:, :, 8:-8, 8:-8], arr)

    def test_tva_geojson_rasterization_and_weights(self) -> None:
        geojson = ROOT / "assets/boundaries/tva_power_service_area.geojson"
        self.assertTrue(geojson.is_file())
        # Coarse 0.25-deg test grid spanning SE US in 0..360 east longitude
        lat = np.arange(30.0, 40.0, 0.25)
        lon = np.arange(265.0, 285.0, 0.25)
        mask = rasterize_geojson_mask(geojson, lat, lon)
        self.assertGreater(int(mask.sum()), 50)
        # Knoxville (~35.96 N, -83.92 W = 276.08 E) must be inside TVA; Miami/Atlantic outside
        r_knox = int(np.argmin(np.abs(lat - 36.0)))
        c_knox = int(np.argmin(np.abs(lon - 276.0)))
        self.assertTrue(bool(mask[r_knox, c_knox]))
        self.assertFalse(bool(mask[0, 0]))
        w = cosine_area_weights(mask, lat)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=6)

    def test_member_first_basin_quantiles(self) -> None:
        # Construct 2 cells with anti-correlated members: pixel-wise P90 sum != member-first P90!
        # Member m has cell0 = m, cell1 = 10 - m -> every member has identical spatial mean = 5.0!
        m_vals = np.arange(11, dtype=np.float32)
        fields = np.zeros((1, 11, 1, 2), dtype=np.float32)
        fields[0, :, 0, 0] = m_vals
        fields[0, :, 0, 1] = 10.0 - m_vals
        weights = np.array([[0.5, 0.5]], dtype=np.float32)
        series, q = member_first_basin_stats(fields, weights, QUANTILES)
        np.testing.assert_allclose(series, 5.0, atol=1e-6)
        np.testing.assert_allclose(q, 5.0, atol=1e-6)

    def test_cf_netcdf4_writer_roundtrip(self) -> None:
        try:
            import netCDF4  # noqa: F401
        except ImportError:
            try:
                import h5py  # noqa: F401
            except ImportError:
                self.skipTest("Neither netCDF4 nor h5py is installed in this Python environment")

        with tempfile.TemporaryDirectory() as tmpdir:
            nc_path = Path(tmpdir) / "test_cf.nc"
            lat = np.linspace(20.5, 22.5, 4, dtype=np.float64)
            lon = np.linspace(270.5, 273.5, 5, dtype=np.float64)
            data = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
            issue_chars = np.frombuffer(b"2020-02-152020-02-22", dtype="S1").reshape(2, 10)
            with CFNetCDF4Writer(nc_path, {"Conventions": "CF-1.8", "status": "complete"}) as nc:
                nc.add_dimension("issue", 2)
                nc.add_dimension("member", 3)
                nc.add_dimension("lat", 4)
                nc.add_dimension("lon", 5)
                nc.add_dimension("bnds", 2)
                nc.add_dimension("quantile", 5)
                nc.add_dimension("date_strlen", 10)
                nc.create_variable("issue", "f8", ("issue",), data=np.array([18307.0, 18314.0]))
                nc.create_variable("member", "i4", ("member",), data=np.array([0, 1, 2], dtype=np.int32))
                nc.create_variable("quantile", "f4", ("quantile",), data=QUANTILES)
                nc.create_variable("bnds", "i4", ("bnds",), data=np.array([0, 1], dtype=np.int32))
                nc.create_variable("date_strlen", "i4", ("date_strlen",), data=np.arange(10, dtype=np.int32))
                nc.create_variable("lat", "f8", ("lat",), attrs={"units": "degrees_north"}, data=lat)
                nc.create_variable("lon", "f8", ("lon",), attrs={"units": "degrees_east"}, data=lon)
                nc.create_variable("issue_date", "S1", ("issue", "date_strlen"), data=issue_chars)
                nc.create_variable("target_window_bnds", "f8", ("issue", "bnds"), data=np.array([[18322.0, 18335.0], [18329.0, 18342.0]]))
                v = nc.create_variable(
                    "tmean", "f4", ("issue", "member", "lat", "lon"),
                    attrs={"units": "degC"}, chunks=(1, 1, 4, 5), compress=True, fill_value=np.float32(np.nan),
                )
                v[0] = data[0]
                v[1] = data[1]

            read_back, attrs = read_nc_variable(nc_path, "tmean")
            self.assertEqual(attrs.get("units"), "degC")
            np.testing.assert_allclose(read_back, data, atol=1e-6)
            dates_back, _ = read_nc_variable(nc_path, "issue_date")
            self.assertEqual(b"".join(dates_back[0].tolist()), b"2020-02-15")
            self.assertEqual(b"".join(dates_back[1].tolist()), b"2020-02-22")


if __name__ == "__main__":
    unittest.main()
