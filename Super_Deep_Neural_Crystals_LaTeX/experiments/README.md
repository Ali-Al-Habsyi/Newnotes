# Experiments for the notes on Super Deep Neural Crystals

The programs in this folder produce every number that the section EXPERIMENTS of
`../Super_Deep_Neural_Crystals_Notes.tex` quotes. They need Python 3 with numpy and nothing else,
and all seeds are fixed.

| program | what it does | writes | time |
|---|---|---|---|
| `exp_structure.py` | A1 to A7: the form of solution `(I - A)^{-1} b` against finite differences, fixed-point iteration, the gain, the slope `alpha`, the Rayleigh quotient, crystals without observations, many data-nodes | `results_structure.json`, `SUMMARY_structure.md` | about 1 minute |
| `exp_two_node.py` | two data-nodes `x1 = a x2`, `x2 = b x1`: observations in the place of all variables against splits | `results_two_node.json` | about 20 seconds |
| `exp_learning.py` | B1 to B4: training by Stochastic Gradient Descent under three directions and several bounds, transcrystallization, multimodality | `results_learning.json`, `SUMMARY_learning.md` | about 5 minutes on 4 cores |
| `exp_count.py` | the count of configurations and of different neural networks, by enumeration and by simulation | `results_count.json` | seconds |
| `make_macros.py` | turns the four result files into the LaTeX macros `\exp...` | standard output | at once |

`crystal_core.py` is the library that `exp_structure.py` uses, and `summary_structure.py` renders its summary.
`run_log.txt` is the log of the run of `exp_structure.py` whose results are stored here.

To reproduce the numbers of the document:

```bash
python3 exp_structure.py
```

```bash
python3 exp_two_node.py
```

```bash
python3 exp_learning.py
```

```bash
python3 exp_count.py
```

```bash
python3 make_macros.py > macros.tex
```

The lines of `macros.tex` replace the block of the document between the comments
`% >>> BEGIN numbers of the experiments` and `% <<< END numbers of the experiments`.

A word on terms. In `SUMMARY_learning.md`, section B3, a "network" is a set of interlinks, and the "effective
number of networks" is the exponential of the entropy of the policy over the sets of interlinks. The document
counts more finely: a neural network is a split together with the interlinks into its free data-nodes
(Theorem "The count"). For an evenly drawn split the effective number of networks in that sense is 30 times the
square root of the number in the summary; `make_macros.py` computes it, and `exp_count.py` checks the count.
