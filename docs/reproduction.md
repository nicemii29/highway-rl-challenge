# Setup and evaluation

[Back to project](../README.md)

This guide covers loading my final merge-v0 checkpoint, evaluating the learned policy and training from scratch.

## Environment

- Colab with a GPU is recommended for full training.
- Recorded merge notebook output: Gymnasium 1.4.0, PyTorch 2.14.1+cu130 (CUDA).
- The requirements file pins Gymnasium. Run the simulator parity check before training, especially if the HighwayEnv dependency version changes.
- Use a PyTorch build compatible with your GPU or CPU. The recorded CUDA build is not required for inference.

## Evaluate the final checkpoint (no training)

1. Open [merge-v0.ipynb](../merge-v0/merge-v0.ipynb) in Colab or a local Jupyter environment.
2. Run Steps 0–3. In a local environment, install dependencies from the repository root first:
   ```bash
   pip install -r requirements.txt
   ```
3. Skip all of Step 4, including training, the 500-seed test cell that expects Best.pt, and weight saving.
4. In Colab, use Step 5.1 to upload the `merge-v0.pt` file. In local Jupyter, put the checkpoint in the notebook working directory, skip Step 5.1 (Colab-only) and make sure the notebook's `WEIGHT_PATH` resolves to the checkpoint.
5. Run Step 5.2 and Step 6. The original public evaluation uses five seeds: 7, 23, 41, 68, 102. The saved output reports mean return 15.038 and mean steps 17.0.
6. Step 7 is optional: it creates GIFs and requires display dependencies (e.g. Xvfb in Linux).

The saved 500-seed evaluation uses the original environment and a separately selected Best.pt checkpoint. Repeating that test with the final checkpoint requires explicitly loading it and evaluating the same seed range in a separate test cell; do not alter the course submission's evaluation loop.

## Train from scratch

Run Steps 0–4, including the simulator parity check before training. Use a fresh working directory to avoid silently resuming existing Stage1.pt, Stage2.pt, Stage3.pt or Best.pt artifacts. Allow roughly seven hours for a full training run, depending on hardware. Parallel random sampling may prevent bit-for-bit reproducibility.

For the optional training checkpoint download cell, use Colab, or skip the download cell and copy/save the weight locally.

## Using the Python modules

The same pipeline is available as Python modules in [`merge-v0/src`](../merge-v0/src). Install the requirements, then run the commands from the `merge-v0` directory:

```bash
pip install -r requirements.txt
cd merge-v0

python -m src.simulator                                 # environment check + simulator parity check
python -m src.evaluate --weights merge-v0.pt            # public 5-seed evaluation
python -m src.evaluate --weights merge-v0.pt --heldout  # + 500 held-out seeds (2,000,000–2,000,499)
python -m src.train --out-dir highway_runs              # full four-stage training (writes Best.pt)
python -m src.train --out-dir smoke --smoke             # short run to check the pipeline end to end
```

With the final checkpoint, `src.evaluate` gives a mean return of 15.038 (17.0 steps) on the five public seeds, and 14.9552 (17.00 steps, 0 / 500 collisions) on the held-out seeds. `evaluate.py --gif-dir <dir>` also saves GIFs and needs display dependencies, as in Step 7. `train.py` reuses stage checkpoints found in `--out-dir`, so use a fresh directory for a clean run. `--smoke` only shrinks iteration counts and batch sizes for a quick pipeline check.
