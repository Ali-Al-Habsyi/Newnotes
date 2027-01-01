# Experiments for the notes on Super Deep Neural Crystals

The programs in this folder produce every number that the section EXPERIMENTS of
`../Super_Deep_Neural_Crystals_Notes.tex` quotes. They need Python 3 with numpy, and `exp_structure.py` and `exp_pages40to59.py` need scipy as well;
all seeds are fixed.

| program | what it does | writes | time |
|---|---|---|---|
| `exp_structure.py` | A1 to A7: the form of solution `(I - A)^{-1} b` against finite differences, fixed-point iteration, the gain, the slope `alpha`, the Rayleigh quotient, crystals without observations, many data-nodes | `results_structure.json`, `SUMMARY_structure.md` | about 1 minute |
| `exp_two_node.py` | two data-nodes `x1 = a x2`, `x2 = b x1`, with bounded observations: observations in the place of all variables against splits | `results_two_node.json` | about 20 seconds |
| `exp_learning.py` | B1 to B4: training by Stochastic Gradient Descent under three directions and several bounds, transcrystallization, multimodality | `results_learning.json`, `SUMMARY_learning.md` | about 5 minutes on 4 cores |
| `exp_count.py` | the count of configurations and of different neural networks, by enumeration and by simulation; the number of steps until every interlink has taken part in training | `results_count.json` | seconds |
| `exp_untrained.py` | the criterion of the crystals of `exp_learning.py` before training, over all 30 splits | `results_untrained.json` | seconds |
| `exp_extensions.py` | C1 to C9, for the notebook pages 21 to 39: the staircase system, which sources of a tree can interact, the first level as one neural network, the circular crystal, a recurrent crystal, the linear crystal under a normal distribution, the agent that switches between crystals, a convolutional crystal, the activation `sigma_{alpha,beta}` and universal approximation with and without thresholds | `results_extensions.json` | about half a minute |
| `exp_test.py` | D0 to D3: the test for interdependency. The statistic for two fixed predictions with the same expected loss, for linear crystals under a normal distribution, for the example of the square, and for the crystals of `exp_learning.py`: for every bound and every run of its sweep, and for twenty runs without a bound with the small step, the crystal of ordinary NN-training against the crystal that was trained over the splits; ordinary NN-training under the bound of its best mean criterion, for the first ten of these runs, against training over the splits with the small step; with the observations whose solution Fixed-point iteration did not find left out of the direction, the twenty runs over the splits with the small step and the runs of the sweep under the bounds 4 and 8 and without a bound once more; and the twenty runs with the small step a third time, with up to 5000 steps of the iteration for the observations whose solution was not found within 500, and with the loss recorded before and after every step whose direction is longer than 16 | `results_test.json` | about 14 minutes on 4 cores |
| `exp_pages40to59.py` | E1 to E9, for the notebook pages 40 to 59: the counts of page 42, alike networks, transcrystallization and prediction in the long term, the four machines and the Tetrahedron, a model that is fitted to its own data, Fixed-point iteration with outdated values, shared parameters and thresholds, the aggregators and the passage from attention to convolution, interdependent zones | `results_pages40to59.json` | about 20 seconds |
| `make_macros.py` | turns the eight result files into the LaTeX macros `\exp...` | standard output | at once |

`crystal_core.py` is the library that `exp_structure.py` and `exp_extensions.py` use, and `summary_structure.py` renders its summary.
`run_log.txt` is the log of the run of `exp_structure.py` whose results are stored here.
`exp_test.py` uses the functions of `exp_learning.py`, trains its crystals again and checks the criteria of the
crystals of the sweep against `results_learning.json`, so that it has to be run after `exp_learning.py`.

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
python3 exp_untrained.py
```

```bash
python3 exp_extensions.py
```

```bash
python3 exp_test.py
```

```bash
python3 exp_pages40to59.py
```

```bash
python3 make_macros.py > macros.tex
```

The lines of `macros.tex` replace the block of the document between the comments
`% >>> BEGIN numbers of the experiments` and `% <<< END numbers of the experiments`.

Standard deviations over runs, in the summaries and in the document, are taken with the number of runs as
divisor (the default of numpy).

A word on terms. In `SUMMARY_learning.md`, section B3, a "network" is a set of interlinks, and the "effective
number of networks" is the exponential of the entropy of the policy over the sets of interlinks. The document
counts more finely: a neural network is a split together with the interlinks into its free data-nodes
(Theorem "The count"). For an evenly drawn split the effective number of networks in that sense is 30 times the
square root of the number in the summary; `make_macros.py` computes it, and `exp_count.py` checks the count.

A word on the criterion. The table of the document, and `exp_untrained.py`, evaluate a crystal on every test
observation under all 30 splits. Section B3 of `exp_learning.py` evaluates with one split per test observation,
drawn once and used for every crystal; the document says so where it quotes those numbers. `exp_test.py`
computes its statistic from the mean over all 30 splits for every test observation, and with that one split per
test observation as well.
