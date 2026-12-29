# Reproducible benchmarks

## Manufactured 3-D heat diffusion

Run the manufactured-solution example, using an analytic heat-equation
eigenmode evaluated in two floating-point precisions and stored as float32:

```bash
python examples/heat_diffusion.py --shape 128 256 256 --chunk-elements 262144
```

The example verifies an acceptable numerical difference on the 3-D field,
then injects one known error and checks its exact coordinate. Each array is
32 MiB at the default shape. The data are synthetic with a known physical
solution, not experimental data or a performance comparison against other
tools. In a reference run (Python 3.12.16, NumPy 2.3.5, Linux CPU), all
8,388,608 values passed the stated tolerance, despite a maximum absolute
error of 2.38 × 10⁻⁷; the injected error was the only tolerance failure at
`[64, 128, 128]`. The script prints timings on your hardware. The illustrative figure is generated
by [examples/plot_heat_diffusion.py](../examples/plot_heat_diffusion.py) (optional
Matplotlib dependency).

### Tests

```bash
python -m unittest -v
```

The optional HDF5/Zarr cases require `pip install '.[all]'`; otherwise
they are skipped. Run the installed module directly:

```bash
python -m array_audit reference.npy candidate.npy
```

## Measured storage benchmark

[examples/storage_benchmark.py](../examples/storage_benchmark.py) compares
two 128 MiB HDF5 float32 fields with an injected 16 × 2 × 3 defect.
On a Linux CPU run using Python 3.12.16, NumPy 2.3.5, h5py 3.16.0 and
262,144-element buffers:

| Method | Peak process RSS | Wall time | Tolerance failures |
|---|---:|---:|---:|
| Eager NumPy `isclose` | 693.5 MiB | 0.62 s | 96 |
| Array Audit (0.3.0) | 64.1 MiB | 1.56 s | 96 |

Array Audit also located the full defect envelope [64, 256, 256] through
[79, 257, 258], computed container and logical hashes and certified the
tolerance decisions. The simple NumPy baseline does less work. This is a
single measured synthetic workload, not a speed or memory guarantee.
Run the script to measure on your own hardware:

```bash
python examples/storage_benchmark.py --shape 128 512 512
```

## Public scientific data: storage round-trip

The [xarray tutorial NCEP reanalysis air-temperature subset](https://github.com/pydata/xarray-data/blob/a35297e9da2cc99c811014f0c8a4297345a5c28d/air_temperature.nc)
contains 3,869,000 packed values. An actual run of
[examples/reanalysis_roundtrip.py](../examples/reanalysis_roundtrip.py) checks
the stored classic NetCDF variable directly, then re-encodes it in NPY,
compressed HDF5 and Zarr. All values match and the canonical logical bit
fingerprint agrees across these representations:

```text
e88680eaa4c79b4d175012dcc134ce55fb554e2f1945740b3aa748bdb84789d4
```

The example explicitly decodes the scale factor (0.01 K per packed unit),
then introduces an artificial 0.1 K defect into a 4 × 3 × 5 region.
The audit finds exactly 60 failed values and the inclusive bounds
[20, 10, 20] through [23, 12, 24] at 0.01 K absolute tolerance.
This is a storage and regression demonstration, not an assessment of
reanalysis model accuracy or an official modified dataset.

Download the [pinned source file](https://raw.githubusercontent.com/pydata/xarray-data/a35297e9da2cc99c811014f0c8a4297345a5c28d/air_temperature.nc)
and run:

```bash
pip install '.[all]'
python examples/reanalysis_roundtrip.py air_temperature.nc
```

Data provided by the NOAA Physical Sciences Laboratory, Boulder, Colorado,
USA via [NCEP/NCAR Reanalysis](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html)
and the [xarray tutorial data repository](https://github.com/pydata/xarray-data).
The original file is not bundled or redistributed here. No affiliation or
endorsement is implied.


## Figures in the README

The temperature image depicts the public NCEP reanalysis data described
above after explicitly applying its 0.01 K packing scale. In the displayed
time slice, an artificial 0.1 K error is inserted in a 3 × 5 rectangle.
The subspace and balance figures use the outputs from the independent
finite-difference and periodic cell-mass experiment.

```bash
pip install '.[all,figures]'
python examples/eigenmode_contract.py --out /tmp/array-audit-example
python examples/plot_scientific_figures.py --experiment /tmp/array-audit-example --netcdf /path/to/air_temperature.nc --out docs
```

The largest principal sine and eigensolver basis can vary across BLAS
and SciPy versions.


## Workflow diagrams

The two vector schematics are authored in TikZ:
[`workflow.tex`](workflow.tex) and [`subspace-angle.tex`](subspace-angle.tex). The former shows illustrative three-dimensional block extraction; the latter depicts two planes sharing a line and their nonzero principal angle.
Build with a TeX distribution containing TikZ and AMS math, then use
`pdftocairo -svg` to convert the resulting PDFs. The repository SVGs
retain the original view boxes and a 1600 px intrinsic width for
full-width rendering in the README.
