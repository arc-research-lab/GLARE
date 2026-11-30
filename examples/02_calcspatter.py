from dsl import *

set_warp_matrix([
    [1.09, 0.089, -21.1],
    [0.054, 1.14, -29.0],
    [0.0001, 0.0002, 1.0],
])

data_021 = InputImage(
    name="data_021",
    height=480,
    width=640,
    total_frames=100,
    path="sample_data/data021_sample.txt",  # Reads input floats from data_021.txt
)

# Persistent cross-frame buffers (initialized once before the loop)
spatterScannedArea = state(init_value=0.0, height=480, width=640)
partSpatter = state(init_value=0.0, height=480, width=640)

# laserLocation is actually calculated elsewhere; placeholder for this example
laserLocation = state(init_value=2.0, height=480, width=640)

with frame_range(0, 10) as i:
  laserFilter = gaussian_gradient_magnitude(data_021, sigma=3.0)
  thresholdLaser = threshold(laserFilter)
  resultLaser = digitize(laserFilter, thresholdLaser)
  resultLaser = where((resultLaser == 0) | (resultLaser == 1), resultLaser ^ 1, resultLaser)
  spatterScannedArea.assign(where(resultLaser == 0, 2, spatterScannedArea))

  dataFilter = gaussian_laplace(data_021, sigma=1.0)
  thresholdSpatter = threshold(dataFilter)
  resultFilter = digitize(dataFilter, thresholdSpatter)
  resultFilter = where((resultFilter == 0) | (resultFilter == 1), resultFilter ^ 1, resultFilter)
  resultFilter = where(spatterScannedArea == 2, 0, resultFilter)

  spatterCount = label(resultFilter)
  partSpatter.assign(where(laserLocation == i, spatterCount, partSpatter))

outputs = {
    "part_spatter": partSpatter,
    "scanned_area": spatterScannedArea,
}