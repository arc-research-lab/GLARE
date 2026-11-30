# **GLARE:** **G**PU **L**PBF **A**ccelerator for **R**eal-time **E**xtraction

GLARE is designed for domain experts who need to perform feature extraction in based on infrared camera video streams. 

GLARE uses a Python-based domain specific language to compile multi-frame image processing pipelines into zero-overhead CUDA code that can be directly compiled and run on any GPU. 

## Prerequisites
* **NVIDIA GPU**
* **CUDA Toolkit** (`nvcc`)
* **Python 3.9+** 

## Installation 
   ```bash
   git clone https://github.com/arc-research-lab/GLARE.git
   cd GLARE
   ```
   
## Quickstart Example
1. Write your desired pipeline (or use a file in ```examples/```)
2. Generate CUDA code from Python pipeline:
```bash
python3 src/generate_code.py examples/01_basic_filter.py
```
3. Compile for GPU:
```bash
nvcc -O3 -arch=native generated.cu -o pipeline
``` 
4. Run on GPU:
```bash
./pipeline 
```

## Supported Operations

| Function / Operator | Description | Output Type | 
| :--- | :--- | :--- |
| ```InputImage(name, height, width, total_frames, path)``` | Declare an input frame stack; reads from the file determined by ```path``` | 2D Frame Stack |
| ```set_warp_matrix(matrix)``` | Sets the 3x3 correction matrix for `warp()`; the code automatically computes transformation coordinates based off of this matrix. | -- | 
| ```frame_range(start, end) as i``` | Provides the range of frames for the computation listed later. Bounds can either be constant ```int``` values or scalar ```Node``` outputs; `i` represents current frame index. | Context, scalar `i` | 
| ```state(init_value=0.0, height=480, width=640)``` | Allocates a persistent single-frame buffer, initialized to `init_value` and carried across frames | 2D Frame | 
| ```state_var.assign(expr)``` | Updates a ```state``` buffer at the end of each frame iteration | -- |
| ```zeros(height, width)```, ```ones(height, width)```, ```full(val, height, width)``` | Creates constant-filled placeholder frames | 2D Frame | 
| ```warp(img, matrix=None)``` | Perspective transformation using precomputed lookup table. | 2D Frame| 
| ```gaussian_laplace(img, sigma=1.0)```| 2D Laplacian of Gaussian filter | 2D Frame | 
| ```gaussian_gradient_magnitude(img, sigma=1.0)``` | 2D Gaussian gradient magnitude | 2D Frame | 
| ```threshold(img)``` | Otsu threshold with 256-bin histogram | Scalar | 
| ```digitize(img, thresh)``` | Binary threshold (1.0 where img >= thresh, else 0.0) | 2D Frame |
| ```label(img)``` | Connected component labeling using s-structure; counts number of groups per frame | Scalar | 
| ```array_min(img) / array_max(img)``` | Minimum or maximum of entire frame | Scalar | 
| ```where(cond, x, y=0.0)``` | Elementwise where (```x``` where ```cond``` is true, else ```y```) | 2D Frame | 
| ```+```, ```-```, ```*```, ```\```, ```maximum```, ```minimum``` | Elementwise arithmetic | 2D Frame | 
| ```>```, ```>=```, ```<```, ```<=```, ```==```, ```!=``` | Elementwise comparisons, produces ```1.0``` or ```0.0``` depending on True or False | 2D Frame | 
| ```\|```, ```&```, ```^```| Elementwise logical OR, logical AND, and integer bitwise XOR | 2D Frame | 

## File Formatting

Input files are expected to be plain-text whitespace-separated floats, ordered as ```total_frames x height x width```. 

Outputs are stored as 2D frames of ```height``` rows with ```width``` floats per row. Per-frame scalars are written as one value per line.