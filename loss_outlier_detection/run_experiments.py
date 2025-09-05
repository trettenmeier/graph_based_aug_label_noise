import os
import sys

# Get the path of the parent directory
parent_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))

# Add the parent directory to sys.path
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import numpy as np
import pandas as pd
import joblib

from sklearn import preprocessing

from create_dataset import make_data_from_real_data, flip_labels
from model import get_model
from trainer import Trainer
from util import calculate_loss_outlier_results, calculate_metrics

import logging

logger = logging.getLogger()
logger.setLevel(logging.WARNING)

from tqdm import tqdm


def run_experiment(desired_pairs, desired_imbalance_ratio, desired_average_item_frequency, std_dev_amount_of_items,
                   num_flips, alpha, beta):
    df, params = make_data_from_real_data(
        desired_pairs=desired_pairs,
        desired_imbalance_ratio=desired_imbalance_ratio,
        desired_average_item_frequency=desired_average_item_frequency,
        std_dev_amount_of_items=std_dev_amount_of_items,
        alpha=alpha,
        beta=beta
    )

    df = flip_labels(df, num_flips=num_flips, label_col="label")
    df["was_flipped"] = df.apply(lambda x: 1 if x["label"] != x["original_label"] else 0, axis=1)

    trainer = Trainer(get_model())
    list_with_hardness, _ = trainer.train(df_train=df)

    hardness_df = pd.DataFrame(list_with_hardness, columns=["left", "right", "other", "loss"])
    df = calculate_loss_outlier_results(df, hardness_df)

    # normalize the values
    x = df.label_noise_loss.values
    x = x.reshape(-1, 1)
    min_max_scaler = preprocessing.MinMaxScaler()
    x_scaled = min_max_scaler.fit_transform(x)
    df["label_noise_loss"] = pd.DataFrame(x_scaled)

    # Get the true labels and predicted scores
    true_labels = df['was_flipped']
    predicted_scores = df['label_noise_loss']

    # Calculate metrics for each threshold and store the results
    results = []
    thresholds = np.arange(0, 1.1, 0.1)
    for threshold in thresholds:
        precision, recall, f1, amount_pos_predictions = calculate_metrics(
            threshold=threshold,
            true_labels=true_labels,
            predicted_scores=predicted_scores
        )
        results.append(
            (round(threshold, 2), round(precision, 2), round(recall, 2), round(f1, 2), amount_pos_predictions))

    # Convert results to a DataFrame for easier analysis
    results_df = pd.DataFrame(results, columns=['Threshold', 'Precision', 'Recall', 'F1', "n_positive_predictions"])
    params["result"] = results_df.to_dict()

    predictions = predicted_scores.values
    true_labels = true_labels.values

    params["predictions"] = predictions
    params["flipped_labels"] = true_labels


    # get more information about dataset
    from graph_augmentation import GraphAugmentation
    graph = GraphAugmentation(df, cols_left=["left"], cols_right=["right"], label="label")
    
    all_edges, n_components_pos, n_components_neg = graph.get_number_of_components()
    all_edges_average_size, pos_average_components_size, neg_edges_average_size = graph.get_average_size_of_components()
    density_all, density_pos, density_neg = graph.get_densities()

    params["n_components_all"] = all_edges
    params["n_components_pos"] = n_components_pos
    params["n_components_neg"] = n_components_neg

    params["avg_size_components_all"] = all_edges_average_size
    params["avg_size_components_pos"] = pos_average_components_size
    params["avg_size_components_neg"] = neg_edges_average_size

    params["density_all"] = density_all
    params["density_pos"] = density_pos
    params["density_neg"] = density_neg

    return params


if __name__ == "__main__":
    all_experiments = {
        "n_unique": [],
        "amount_of_unique_items_per_class": [],
        "positives": [],
        "negatives": [],
        "dataset_size": [],
        "desired_positives": [],
        "desired_negatives": [],
        "desired_imbalance_ratio": [],
        "desired_pairs": [],
        "desired_average_item_frequency": [],
        "std_dev_amount_of_items": [],
        "skew": [],
        "num_flips": [],
        "result": [],
        "predictions": [],
        "flipped_labels": [],
        "n_components_all": [],
        "n_components_pos": [],
        "n_components_neg": [],
        "avg_size_components_all": [],
        "avg_size_components_pos": [],
        "avg_size_components_neg": [],
        "density_all": [],
        "density_pos": [],
        "density_neg": []

    }

    DESIRED_IMBALANCE_RATIOS = [2, 3, 4]
    desired_average_item_frequencies = [2, 3, 4]
    DESIRED_STD_DEV_AMOUNT_OF_ITEMS = [0, 2]
    skews = [1, 3,5,7]
    NUM_FLIPS = [100, 200, 300, 400, 500]
    NUMBER_OF_EXPERIMENTS = 1

    for imbalance_ratio in tqdm(DESIRED_IMBALANCE_RATIOS):
        for average_frequency in desired_average_item_frequencies:
            for std_dev in DESIRED_STD_DEV_AMOUNT_OF_ITEMS:
                for num_flip in tqdm(NUM_FLIPS):
                    for skew in skews:
                        for _ in range(NUMBER_OF_EXPERIMENTS):
                            result = run_experiment(
                                desired_pairs=10000,
                                desired_imbalance_ratio=imbalance_ratio,
                                desired_average_item_frequency=average_frequency,
                                std_dev_amount_of_items=std_dev,
                                num_flips=num_flip,
                                alpha=skew,
                                beta=skew
                            )

                            all_experiments["n_unique"].append(result["n_unique"])
                            all_experiments["num_flips"].append(num_flip)
                            all_experiments["amount_of_unique_items_per_class"].append(
                                result["amount_of_unique_items_per_class"])
                            all_experiments["positives"].append(result["positives"])
                            all_experiments["negatives"].append(result["negatives"])
                            all_experiments["dataset_size"].append(result["dataset_size"])
                            all_experiments["desired_positives"].append(result["desired_positives"])
                            all_experiments["desired_negatives"].append(result["desired_negatives"])
                            all_experiments["desired_imbalance_ratio"].append(result["desired_imbalance_ratio"])
                            all_experiments["desired_pairs"].append(result["desired_pairs"])
                            all_experiments["skew"].append(skew)
                            all_experiments["desired_average_item_frequency"].append(
                                result["desired_average_item_frequency"])

                            all_experiments["std_dev_amount_of_items"].append(result["std_dev_amount_of_items"])
                            all_experiments["result"].append(result["result"])
                            all_experiments["predictions"].append(result["predictions"])
                            all_experiments["flipped_labels"].append(result["flipped_labels"])

                            all_experiments["n_components_all"].append(result["n_components_all"])
                            all_experiments["n_components_pos"].append(result["n_components_pos"])
                            all_experiments["n_components_neg"].append(result["n_components_neg"])

                            all_experiments["avg_size_components_all"].append(result["avg_size_components_all"])
                            all_experiments["avg_size_components_pos"].append(result["avg_size_components_pos"])
                            all_experiments["avg_size_components_neg"].append(result["avg_size_components_neg"])

                            all_experiments["density_all"].append(result["density_all"])
                            all_experiments["density_pos"].append(result["density_pos"])
                            all_experiments["density_neg"].append(result["density_neg"])

    joblib.dump(pd.DataFrame(all_experiments), "loss_outlier_detection_experiment_results.joblib")
