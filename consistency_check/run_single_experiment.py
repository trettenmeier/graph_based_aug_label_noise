import joblib

from run_experiments import run_experiment
import logging
import pandas as pd
import numpy as np
import random

if __name__ == "__main__":
    random.seed(123)
    np.random.seed(123)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    desired_pairs = 10000
    ratio = 1
    frequency = 3
    number_of_experiments = 1
    skew_factor = 2
    std_dev_amount_of_items = 3

    result = run_experiment(desired_pairs, ratio, frequency, number_of_experiments, skew_factor, std_dev_amount_of_items)

    df = pd.DataFrame(result)
    joblib.dump(df, "result_single_experiment")
