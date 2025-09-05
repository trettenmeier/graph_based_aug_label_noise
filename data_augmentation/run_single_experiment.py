import joblib
import pandas as pd

from run_experiments import run_experiment, get_schema
import logging


if __name__ == "__main__":
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    import random
    random.seed(123)
    import numpy as np
    np.random.seed(123)

    final_results = get_schema()

    for _ in range(10):
        result = run_experiment(
            desired_pairs=1000,
            desired_imbalance_ratio=1,
            desired_average_item_frequency=2,
            skew_factor=2,          # this is now a, b from a beta distribution
            std_dev_amount_of_items=0,
            number_of_experiments=1
        )

        for key in final_results:
            final_results[key].extend(result[key])

    final_df = pd.DataFrame(final_results)
    joblib.dump(final_df, "result_single_experiment.joblib")
