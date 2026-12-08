# Map boundaries

The administrative boundary files in this directory come from the Natural Earth 1:50m
cultural-vector dataset:

- `ne_50m_admin_0_countries.geojson`
- `ne_50m_admin_1_states_provinces.geojson`

`ne_50m_lakes_conus.geojson` contains Natural Earth 1:50m lake polygons whose
bounding boxes intersect the contiguous United States map extent (126°W–66°W,
24°N–51°N). The source geometry is preserved. The full source file has SHA-256
`d350b75978b26fe839b797c2c529b2fb8f47fb3983c03f4964e36d5df9378a52`.

`usgs_wbd_huc4_cases.geojson.gz` contains unmodified USGS Watershed Boundary
Dataset polygons for HUC4 units 0303, 0509, 1401, and 1709. The polygons are
queried in EPSG:4326 from the [USGS HUC4 service](https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/2).

Natural Earth data are in the public domain. The files were obtained from the
official Natural Earth vector repository maintained at
https://github.com/nvkelso/natural-earth-vector.
