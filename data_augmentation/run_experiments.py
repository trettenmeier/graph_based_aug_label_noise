import concurrent.futures
from tqdm import tqdm
import pandas as pd
import joblib
import random

from graph import GraphAugmentation
from create_data import make_data


def get_schema():
    return {
        "desired_pairs": [],
        "dataset_size": [],
        "desired_positives": [],
        "actual_positives": [],
        "desired_negatives": [],
        "actual_negatives": [],
        "desired_imbalance_ratio": [],
        "actual_imbalance_ratio": [],
        "desired_average_item_frequency": [],
        "amount_of_classes": [],
        "n_unique": [],
        "amount_of_unique_items_per_class": [],
        "skew_factor": [],
        "std_dev_amount_of_items": [],

        "actual_std_dev_amount_of_items": [],
        "actual_average_item_frequency": [],

        "n_components_all": [],
        "n_components_pos": [],
        "n_components_neg": [],

        "avg_size_components_all": [],
        "avg_size_components_pos": [],
        "avg_size_components_neg": [],

        "density_all": [],
        "density_pos": [],
        "density_neg": [],

        "positives_after_augmentation": [],
        "negatives_after_augmentation": [],
        "datapoints_after_augmentation": []

    }


def run_experiment(desired_pairs, desired_imbalance_ratio, desired_average_item_frequency, number_of_experiments,
                   skew_factor, std_dev_amount_of_items):
    experiment_result = get_schema()

    for _ in range(number_of_experiments):
        df, params = make_data(
            desired_pairs=desired_pairs,
            desired_imbalance_ratio=desired_imbalance_ratio,
            desired_average_item_frequency=desired_average_item_frequency,
            skew_factor=skew_factor,
            std_dev_amount_of_items=std_dev_amount_of_items
        )

        graph = GraphAugmentation(df=df, cols_left=["left"], cols_right=["right"], label="label")
        n_positives, n_negatives, n_total = graph.all_pairs

        df_temp = pd.DataFrame({"nodes": graph.node_list})
        actual_std_dev_amount_of_items = round(df_temp["nodes"].value_counts().std(), 1)
        actual_average_item_frequency = round(df_temp["nodes"].value_counts().mean(), 1)

        experiment_result["actual_std_dev_amount_of_items"].append(actual_std_dev_amount_of_items)
        experiment_result["actual_average_item_frequency"].append(actual_average_item_frequency)

        all_edges, n_components_pos, n_components_neg = graph.get_number_of_components()
        all_edges_average_size, pos_average_components_size, neg_edges_average_size = graph.get_average_size_of_components()
        density_all, density_pos, density_neg = graph.get_densities()

        experiment_result["n_components_all"].append(all_edges)
        experiment_result["n_components_pos"].append(n_components_pos)
        experiment_result["n_components_neg"].append(n_components_neg)

        experiment_result["avg_size_components_all"].append(all_edges_average_size)
        experiment_result["avg_size_components_pos"].append(pos_average_components_size)
        experiment_result["avg_size_components_neg"].append(neg_edges_average_size)

        experiment_result["density_all"].append(density_all)
        experiment_result["density_pos"].append(density_pos)
        experiment_result["density_neg"].append(density_neg)

        experiment_result["positives_after_augmentation"].append(n_positives)
        experiment_result["negatives_after_augmentation"].append(n_negatives)
        experiment_result["datapoints_after_augmentation"].append(n_total)

        experiment_result["amount_of_classes"].append(params["amount_of_classes"])
        experiment_result["n_unique"].append(params["n_unique"])
        experiment_result["amount_of_unique_items_per_class"].append(params["amount of unique items per class"])
        experiment_result["actual_positives"].append(params["positives"])
        experiment_result["actual_negatives"].append(params["negatives"])
        experiment_result["desired_positives"].append(params["desired_positives"])
        experiment_result["desired_negatives"].append(params["desired_negatives"])
        experiment_result["desired_imbalance_ratio"].append(params["desired_imbalance_ratio"])
        experiment_result["skew_factor"].append(params["skew_factor"])
        experiment_result["std_dev_amount_of_items"].append(params["std_dev_amount_of_items"])
        experiment_result["desired_pairs"].append(params["desired_pairs"])
        experiment_result["desired_average_item_frequency"].append(params["desired_average_item_frequency"])
        experiment_result["dataset_size"].append(params["dataset_size"])
        experiment_result["actual_imbalance_ratio"].append(round(params["negatives"] / params["positives"], 2))

    return experiment_result


if __name__ == "__main__":
    desired_pairs = [1000, 5000, 10000, 50000]  # this is approx the median of the ten real-world datasets
    number_of_experiments = 10
    desired_imbalance_ratios = [1, 3, 5, 7]
    desired_average_item_frequencies = [2, 3, 4]
    skew_factor = [1, 3, 5, 7]  # beta from the beta distribution
    std_dev_amount_of_items = [0, 2, 4]

    all_experiments = [
        (pairs, ratio, frequency, skew, std_dev)
        for pairs in desired_pairs
        for ratio in desired_imbalance_ratios
        for frequency in desired_average_item_frequencies
        for skew in skew_factor
        for std_dev in std_dev_amount_of_items
    ]

    random.shuffle(all_experiments)
    final_results = get_schema()

    with concurrent.futures.ProcessPoolExecutor() as executor:
        futures = [executor.submit(run_experiment, pairs, ratio, frequency, number_of_experiments, skew_factor,
                                   std_dev_amount_of_items)
                   for pairs, ratio, frequency, skew_factor, std_dev_amount_of_items in all_experiments]

        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            result = future.result()
            for key in final_results:
                final_results[key].extend(result[key])

    final_df = pd.DataFrame(final_results)
    joblib.dump(final_df, "data_augmentation_experiment_results.joblib")
    print("all done.")
