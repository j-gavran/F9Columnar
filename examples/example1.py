"""Example 1: making dummy ROOT inputs

This example makes the ROOT files for other examples to use. You do not need real data to run the other
examples. The `AwkwardEventGenerator` class makes random events with the same structure as a real ntuples.

The generator makes 100000 events. Each event has 0 to 5 electrons and 0 to 5 muons. The number of
particles per event is random, an event with no particle is possible. This is important, the code in the
other examples must handle these empty events.

A specification is a dictionary. It gives the name and the distribution of each variable. There are two
types of specification:

- The flat specification gives one value for each event, for example the event weight.
- The jagged specification gives one value for each particle, for example the pT of an electron.

The generator knows these distributions:

- `pt` makes a power law distribution, which is similar to a real collider spectrum. The values are in MeV.
- `eta` makes a normal distribution of the pseudorapidity.
- `phi` makes a uniform distribution between -pi and pi.
- `uniform`, `normal` and `exp` make the standard distributions.

The `from_spec_to_dict` method makes the arrays from the two specifications. The `to_root` method writes
the arrays to disk. The `n_splits` parameter divides the events into 5 files.

"""

import logging
import os

from f9columnar.utils.ak_events import AwkwardEventGenerator, FlatSpec, JaggedSpec
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

if __name__ == "__main__":
    # initialize the event generator with 100k events and 0-5 particles per event
    gen = AwkwardEventGenerator(n_events=100000, min_particles=0, max_particles=5)

    # event weight is a flat variable
    flat_spec: FlatSpec = {
        "weight": {"dist_type": "normal", "params": {"mean": 1.0, "stddev": 0.1}},
    }
    # particle kinematics are jagged variables
    jagged_spec: JaggedSpec = {
        "el": {
            "pt": {"dist_type": "pt", "params": {"pt_min": 2.0e4, "pt_max": 3.0e5, "n": 5.0}},
            "eta": {"dist_type": "eta", "params": {}},
            "phi": {"dist_type": "phi", "params": {}},
        },
        "mu": {
            "pt": {"dist_type": "pt", "params": {"pt_min": 2.0e4, "pt_max": 5.0e5, "n": 5.0}},
            "eta": {"dist_type": "eta", "params": {}},
            "phi": {"dist_type": "phi", "params": {}},
        },
    }

    data_path = os.path.join(os.path.dirname(__file__), "data/simpleNTuple.root")

    # generate the arrays from the specifications
    logging.info(f"Generating {gen.n_events} events with {gen.min_particles}-{gen.max_particles} particles per event")
    arrays = gen.from_spec_to_dict(flat_spec=flat_spec, jagged_spec=jagged_spec)

    logging.info("Generated arrays:")
    for k in arrays.keys():
        logging.info(f"Array {k}: {arrays[k]}")

    # save the arrays to a ROOT file with 5 splits
    logging.info(f"Writing dummy ROOT files to {data_path}")
    gen.to_root(arrays, file_path=data_path, tree_name="physics", n_splits=5)
