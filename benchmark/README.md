# Benchmark

1. Plot the <i>E</i><sub>T</sub><sup>miss</sup> of all events.
2. Plot the <i>p</i><sub>T</sub> of all jets.
3. Plot the <i>p</i><sub>T</sub> of jets with |<i>η</i>| < 1.
4. Plot the <i>E</i><sub>T</sub><sup>miss</sup> of events that have at least two jets with <i>p</i><sub>T</sub> > 40 GeV.
5. Plot the <i>E</i><sub>T</sub><sup>miss</sup> of events that have an opposite-charge muon pair with an invariant mass between 60 and 120 GeV.
6. For events with at least three jets, plot the <i>p</i><sub>T</sub> of the trijet four-momentum that has the invariant mass closest to 172.5 GeV in each event and plot the maximum <i>b</i>-tagging discriminant value among the jets in this trijet.
7. Plot the scalar sum in each event of the <i>p</i><sub>T</sub> of jets with <i>p</i><sub>T</sub> > 30 GeV that are not within 0.4 in Δ<i>R</i> of any light lepton with <i>p</i><sub>T</sub> > 10 GeV.
8. For events with at least three light leptons and a same-flavor opposite-charge light lepton pair, find such a pair that has the invariant mass closest to 91.2 GeV in each event and plot the transverse mass of the system consisting of the missing tranverse momentum and the highest-<i>p</i><sub>T</sub> light lepton not in this pair.

## Input data files

* [Converted to NanoAOD](https://github.com/cms-opendata-analyses/AOD2NanoAODOutreachTool) from [2012 CMS open data](http://opendata.cern.ch/record/6021) (16 GiB, 53 million events):

```
root://eospublic.cern.ch//eos/root-eos/benchmark/Run2012B_SingleMu.root
```

## RDataFrame benchmark

Setup the environment

```shell
f9alma9
setupATLAS
lsetup "views LCG_104b x86_64-el9-gcc13-opt"
```

and run

```shell
g++ -O3 $(root-config --cflags --libs) -o root_benchmark root_benchmark.cxx
./root_benchmark <ncores> Run2012B_SingleMu.root
```

## Coffea benchmark

Setup the environment same as above and run

```shell
python3 coffea_benchmark.py
```

## References

[1] - https://github.com/iris-hep/adl-benchmarks-index
[2] - https://github.com/nsmith-/coffea-benchmarks
