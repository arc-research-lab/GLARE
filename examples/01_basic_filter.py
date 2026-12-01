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
    path="preprocessed_dataset/layer_0000_em_0.210000.bin",  # Reads input floats from data_021.txt
)

with frame_range(0, 10):
  warped = warp(data_021)
  blurred = gaussian_laplace(warped, sigma=1.0)

outputs = {
    "filtered_out": blurred,
}