import datetime
import os
import time

import pandas as pd


def read_arc_state():
    os.system("act stat -a > arc_stat.txt")
    os.system("mv arc_stat.txt logs/arc_stat.txt")

    df = pd.read_csv("logs/arc_stat.txt", delimiter=r"\s+")

    os.system("rm -f logs/arc_stat.txt")

    return df


def arc_monitor(rate=5):
    while True:
        df = read_arc_state()
        state, arc_state = df["State"], df["arcstate"]

        print(26 * "=")
        print(datetime.datetime.now())
        print(26 * "=")
        print(state.value_counts())
        print(26 * "-")
        print(arc_state.value_counts())
        print(26 * "=" + "\n")

        time.sleep(rate)


if __name__ == "__main__":
    # need to pip install pandas in act_venv
    arc_monitor()
