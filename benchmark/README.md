# Benchmark

### Tasks (queries)

1. Plot the <i>E</i><sub>T</sub><sup>miss</sup> of all events.
2. Plot the <i>p</i><sub>T</sub> of all jets.
3. Plot the <i>p</i><sub>T</sub> of jets with |<i>η</i>| < 1.
4. Plot the <i>E</i><sub>T</sub><sup>miss</sup> of events that have at least two jets with <i>p</i><sub>T</sub> > 40 GeV.
5. Plot the <i>E</i><sub>T</sub><sup>miss</sup> of events that have an opposite-charge muon pair with an invariant mass between 60 and 120 GeV.
6. For events with at least three jets, plot the <i>p</i><sub>T</sub> of the trijet four-momentum that has the invariant mass closest to 172.5 GeV in each event and plot the maximum <i>b</i>-tagging discriminant value among the jets in this trijet.
7. Plot the scalar sum in each event of the <i>p</i><sub>T</sub> of jets with <i>p</i><sub>T</sub> > 30 GeV that are not within 0.4 in Δ<i>R</i> of any light lepton with <i>p</i><sub>T</sub> > 10 GeV.
8. For events with at least three light leptons and a same-flavor opposite-charge light lepton pair, find such a pair that has the invariant mass closest to 91.2 GeV in each event and plot the transverse mass of the system consisting of the missing tranverse momentum and the highest-<i>p</i><sub>T</sub> light lepton not in this pair.

## Input data files

[Converted to NanoAOD](https://github.com/cms-opendata-analyses/AOD2NanoAODOutreachTool) from [2012 CMS open data](http://opendata.cern.ch/record/6021) (16 GiB, 53 million events):

```
root://eospublic.cern.ch//eos/root-eos/benchmark/Run2012B_SingleMu.root
```

## Benchmarks

### RDataFrame

Setup the environment (this will setup `ROOT 6.30.06` and `coffea 0.7.21`)

```shell
f9alma9
setupATLAS
lsetup "views LCG_104b x86_64-el9-gcc13-opt"
```

and run

```shell
g++ -O3 $(root-config --cflags --libs) -o benchmark/root_benchmark benchmark/root_benchmark.cxx
benchmark/root_benchmark <ncores> benchmark/data/Run2012B_SingleMu.root
```

### Coffea

Setup the environment same as above and run

```shell
python3 benchmark/coffea_benchmark.py
```

### f9columnar

Run (using `torch 2.4.0` and `uproot 5.3.10`)

```shell
python3 benchmark/f9columnar_benchmark.py
```

## Results

Best of 3 runs for each query given in seconds with 12-core AMD Ryzen 9 7900X is shown below. Note that the results are not directly comparable due to different implementations and optimizations. `step_size` was also not optimized for any of the benchmarks (it was in the range from 2^17 to 2^19 depending on memory usage).

### 1 worker

| Benchmark | RDataFrame | Coffea | f9columnar |
| :-------: | :--------: | :----: | :--------: |
| Q1        | 2.308      | 5.829  | 1.190      |
| Q2        | 6.291      | 8.368  | 4.143      |
| Q3        | 10.585     | 12.250 | 7.530      |
| Q4        | 9.886      | 9.630  | 5.849      |
| Q5        | 11.902     | 16.477 | 13.172     |
| Q6        | 40.313     | 122.826| 137.089    |
| Q7        | 35.345     | 32.761 | 26.888     |
| Q8        | 16.408     | 25.072 | 24.646     |

### 24 workers

| Benchmark | RDataFrame | Coffea | f9columnar |
| :-------: | :--------: | :----: | :--------: |
| Q1        | 0.234      | 1.889  | 0.563      |
| Q2        | 0.466      | 1.907  | 1.553      |
| Q3        | 0.776      | 2.310  | 2.798      |
| Q4        | 0.724      | 2.063  | 1.801      |
| Q5        | 0.948      | 3.280  | 2.684      |
| Q6        | 2.983      | 26.537 | 64.802     |
| Q7        | 2.801      | 7.023  | 7.457      |
| Q8        | 1.273      | 4.342  | 8.871      |


## References

[1] - https://github.com/iris-hep/adl-benchmarks-index  
[2] - https://github.com/CoffeaTeam/coffea-benchmarks  
[3] - https://indico.fnal.gov/event/23628/contributions/241029  
