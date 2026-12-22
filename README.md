# sdjko - Semi-Discrete JKO flows (towards the standard Gaussian)

Numerical experiments for the paper [Iterating semi-discrete JKO steps by stochastic approximation](https://arxiv.org/abs/2612.26235) from [T. O. Gallouët](https://gallouet.github.io/), [Q. Giton](https://quentingiton.github.io/) and [Z. Kobeissi](https://ziadkobeissi.github.io/).

## Requirements

The code needs Python 3.11 or later. Install the dependencies with
```bash
pip install "numpy==2.4.6" scipy matplotlib POT "pysdot==0.2.39"
```
Not every experiment needs every package:
- `numpy` and `scipy` are needed everywhere;
- `POT` is needed to measure distances in dimension $d\geq2$;
- [`pysdot`](https://github.com/sd-ot/pysdot) is only needed for experiment `e4`;
- `matplotlib` is only needed to draw the figures.

## The experiments

There are five experiments. Each one runs the scheme over a grid of parameters, for example several values of the time step $\tau$ and of the number $N$ of points.

**`e1`: the flow in dimension 1.** The starting cloud is a mixture of two narrow Gaussians, centred at $-2$ and $2$. The flow runs up to time $t=3$, for $\tau\in\{0.01, 0.03, 0.1\}$ and $N$ from $64$ to $512$. After each step, it records the $W_2$ distance to the standard Gaussian (exactly).

**`e1_supp`: the flow in dimension 2.** This is a supplement to `e1`. The starting cloud is far from the Gaussian: either two moons, or a ring of eight Gaussians. It records the cloud after each step, and the $W_2$ distance to the standard Gaussian it settles at.

**`e2`: the separation assumption.** This experiments runs in dimension $2$, $3$ and $5$. After each step, it computes $N^\frac{1}{d}\min_{i\neq j}\|x_i-x_j\|$. In dimension $2$, it also computes the cells' shapes.

**`e3`: how the final distance depends on the dimension.** The flow starts from a sample of the standard Gaussian, with $\tau=0.1$. It runs in dimensions $1$, $2$, $3$, $5$ and $10$, with $N$ from $64$ to $2048$. It records the $W_2$ distance to the standard Gaussian over the last ten steps.

**`e4`: one step with large $\tau$.** As $\tau$ grows, one step of the scheme should get close to the optimal transport from the standard Gaussian onto the point cloud. The new cloud should then get close to one step of Lloyd's algorithm. This experiment checks this for $\tau$ from $1$ to $1000$. The reference transport is computed by `pysdot`.

## Usage

You can run any experiment by giving its name:
```bash
python sdjko.py e1
```
The name is one of `e1`, `e1_supp`, `e2`, `e3`, and `e4`.

The command computes every point of the chosen experiment's grid, one after the other. Each point is saved in its own file, in `results/e1/`. Use `--out` to choose another folder.

If the run stops, run the same command again. It automatically skips the points already on disk, and computes what remains.

Be warned that the experiments are **slow** at the paper's parameters. A single point can take a few GB of memory.

## Options

- `--set NAME=VALUE` changes a parameter for every point, for example `--set n_step=3`. This is useful for a quick test run. To change several parameters, use `--set` once for each:
    ```bash
    python sdjko.py e1 --set n_steps=3 --set k_max=1000
    ```
- `--faithful` runs the algorithm (almost) exactly as the paper states. By defaults, the code runs a faster variant. The results go into `results/e1_faithful/`.
- `--no-resume` recomputes the points already on the disk.

## Drawing the figures

Once some points are computed, run
```bash
python sdjko_figures.py
```
It draws a figure for every experiment it finds points for, in `figures/`. An unfinished run gives figures with fewer curves.

To draw the figures of some experiments only, name them:
```bash
python sdjko_figures.py e1 e4
```
Use `--points` and `--out` to change where it reads the points and where it writes the figures.

## Precomputed results

The figures in the repo come from the results you can find on Zenodo: [doi:10.5281/zenodo.24938930](https://doi.org/10.5281/zenodo.24938930).

To use them, unzip the archive at the root of this repository.
The points then sit in `results/`, and `python sdjko_figures.py` draws the figures from them.