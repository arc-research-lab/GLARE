import argparse
from pathlib import Path
import runpy
from dsl import generate_cuda

def main():
  parser = argparse.ArgumentParser(
      description="Compile a DSL pipeline script to CUDA."
  )
  parser.add_argument(
      "pipeline_file", help="Path to the user's Python pipeline script"
  )
  parser.add_argument(
      "-o", "--output", default="generated.cu", help="Output .cu filename"
  )
  args = parser.parse_args()

  # Execute the user's script and inspect its global variables
  namespace = runpy.run_path(args.pipeline_file)

  if "outputs" not in namespace or not isinstance(namespace["outputs"], dict):
    raise ValueError(
        f"{args.pipeline_file} must define an `outputs = {{...}}` dictionary."
    )

  cuda_code = generate_cuda(namespace["outputs"])
  Path(args.output).write_text(cuda_code)
  print(f"Compiled {args.pipeline_file} -> {args.output}")


if __name__ == "__main__":
  main()