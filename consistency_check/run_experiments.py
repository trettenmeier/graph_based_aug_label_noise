import concurrent.futures
from tqdm import tqdm
import pandas as pd
import joblib
import random
import logging

from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from graph import GraphAugmentation

from create_data import make_data, flip_labels


def get_metrics(df):
    precision = round(
        precision_score(y_true=df["was_flipped"], y_pred=df["label_noise"], zero_division=0), 2)
    recall = round(
        recall_score(y_true=df["was_flipped"], y_pred=df["label_noise"], zero_division=0), 2)
    f1 = round(
        f1_score(y_true=df["was_flipped"], y_pred=df["label_noise"], zero_division=0), 2)

    precision = round(precision, 2)
    recall = round(recall, 2)

    tn, fp, fn, tp = confusion_matrix(y_true=df["was_flipped"], y_pred=df["label_noise"]).ravel()

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,

    }


def get_schema():
    return {
        "precision": [],
        "recall": [],
        "f1_score": [],

        "tp": [],
        "fp": [],
        "tn": [],
        "fn": [],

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
        "average_item_frequency": [],
        "std_dev_amount_of_items": [],
        "num_flips": [],
        "n_cycles": [],
        "avg_size_cycles": [],

        "n_components_all": [],
        "n_components_pos": [],
        "n_components_neg": [],
        "avg_size_components_all": [],
        "avg_size_components_pos": [],
        "avg_size_components_neg": [],
        "density_all": [],
        "density_pos": [],
        "density_neg": [],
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
        # between 1 and 5 percent label noise:
        min_noise = int(desired_pairs * 0.01)
        max_noise = int(desired_pairs * 0.05)

        num_flip = random.randint(min_noise, max_noise)
        logging.info(f"num_flips: {num_flip}")
        df = flip_labels(df, num_flips=num_flip, label_col="label")

        df["was_flipped"] = df.apply(lambda x: 1 if x["label"] != x["original_label"] else 0, axis=1)

        graph = GraphAugmentation(df=df, cols_left=["left"], cols_right=["right"], label="label")
        df_new = graph.find_inconsistencies_in_original_data()
        n_cycles = graph.get_number_of_cycles()
        avg_size_cycles = graph.get_avg_size_of_cycles()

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

        df_temp = pd.DataFrame({"nodes": graph.node_list})
        std_dev_amount_of_items = round(df_temp["nodes"].value_counts().std(), 1)
        average_item_frequency = round(df_temp["nodes"].value_counts().mean(), 1)

        result = get_metrics(df_new)
        experiment_result["precision"].append(result["precision"])
        experiment_result["recall"].append(result["recall"])
        experiment_result["f1_score"].append(result["f1_score"])

        experiment_result["tp"].append(result["tp"])
        experiment_result["fp"].append(result["fp"])
        experiment_result["tn"].append(result["tn"])
        experiment_result["fn"].append(result["fn"])

        experiment_result["n_cycles"].append(n_cycles)
        experiment_result["avg_size_cycles"].append(avg_size_cycles)

        experiment_result["num_flips"].append(num_flip)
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
        experiment_result["average_item_frequency"].append(average_item_frequency)
        experiment_result["dataset_size"].append(params["dataset_size"])
        experiment_result["actual_imbalance_ratio"].append(round(params["negatives"] / params["positives"], 2))

    return experiment_result


if __name__ == "__main__":
    desired_pairs = 10_000
    number_of_experiments = 100
    desired_imbalance_ratios = [1, 3, 5]
    desired_average_item_frequencies = [2, 3, 4]
    skew_factor = [1, 3, 5]
    std_dev_amount_of_items = [0, 3, 5, 7]

    all_experiments = [
        (ratio, frequency, skew, std_dev)
        for ratio in desired_imbalance_ratios
        for frequency in desired_average_item_frequencies
        for skew in skew_factor
        for std_dev in std_dev_amount_of_items
    ]

    final_results = get_schema()

    with concurrent.futures.ProcessPoolExecutor() as executor:
        futures = [executor.submit(run_experiment, desired_pairs, ratio, frequency, number_of_experiments, skew_factor,
                                   std_dev_amount_of_items)
                   for ratio, frequency, skew_factor, std_dev_amount_of_items in all_experiments]

        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            result = future.result()
            for key in final_results:
                final_results[key].extend(result[key])

    final_df = pd.DataFrame(final_results)
    joblib.dump(final_df, "consistency_check_experiment_results.joblib")
    print("all done.")
