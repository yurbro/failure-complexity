# Code for "Failure complexity of linear optimization over unknown convex sets"

Yu Zhang and Pengcheng Wu, School of Chemistry and Chemical Engineering, University of Surrey, Guildford, United Kingdom.

The code reproduces the PID example of Section 5 (Table 1 and Fig. 3), draws Figs. 1 and 2, and tests the statements of the paper numerically on random instances. The tests are not part of the proofs. No data set is used.

| File | Purpose | Run time |
|---|---|---|
| `example.py` | Algorithms 1 and 2 on the PID loop and against the adversary of Theorem 1. Writes `example.json`. | about 20 s |
| `table1.py` | Prints Table 1 from `example.json`. | below 1 s |
| `checks.py` | Numerical tests of the statements on random instances. | about 40 s |
| `figures/make_figs.py` | Writes the TikZ pictures of Figs. 1 to 3. | about 1 s |
| `figures/preview.tex` | Shows the three pictures in one PDF. | |
| `example.json` | Output of `example.py`, for comparison. | |

## Use

Python 3.10 or later with NumPy is needed. The computation uses 80-bit numbers (`numpy.longdouble`), which are available on x86 processors with Linux or macOS, but not on Windows and not on ARM processors. On Windows, use the Windows Subsystem for Linux.

    pip install -r requirements.txt
    python example.py
    python table1.py
    python checks.py
    python figures/make_figs.py
    cd figures && pdflatex preview.tex

All random numbers have fixed seeds. Tested with Python 3.13 and NumPy 2.6.0 on Linux.

## Citation

Y. Zhang, P. Wu, Code for "Failure complexity of linear optimization over unknown convex sets", version 1.0.0, Zenodo, 2027. https://doi.org/10.5281/zenodo.25867747

The repository is https://github.com/yurbro/failure-complexity.

## License

MIT, see `LICENSE`.
