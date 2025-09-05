from sklearn.metrics import f1_score, precision_score, recall_score


def calculate_metrics(threshold, true_labels, predicted_scores):
    # Convert predicted scores to binary labels based on the threshold
    predicted_labels = (predicted_scores >= threshold).astype(int)
    predicted_labels = predicted_labels.values
    true_labels = true_labels.values

    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels)
    f1 = f1_score(true_labels, predicted_labels)
    amount_pos_predictions = sum(predicted_labels)

    return precision, recall, f1, amount_pos_predictions


# Define the function to calculate the average loss per node
def calculate_loss_outlier_results(df, hardness_df):
    df["hashed_left"] = df.apply(lambda x: hash(x["left"]), axis=1)
    df["hashed_right"] = df.apply(lambda x: hash(x["right"]), axis=1)

    # Precompute relevant losses for each left and right node
    left_losses = hardness_df.groupby("left")["loss"].apply(list).to_dict()
    right_losses = hardness_df.groupby("right")["loss"].apply(list).to_dict()

    def calculate_average_loss_per_node(x):
        left_node = x["hashed_left"]
        right_node = x["hashed_right"]
        
        # Get relevant losses from precomputed dictionaries
        relevant_losses_left = left_losses.get(left_node, []) + right_losses.get(left_node, [])
        relevant_losses_right = left_losses.get(right_node, []) + right_losses.get(right_node, [])
        
        if not relevant_losses_left and not relevant_losses_right:
            return 0
        
        avg_loss_left = sum(relevant_losses_left) / len(relevant_losses_left) if relevant_losses_left else 0
        avg_loss_right = sum(relevant_losses_right) / len(relevant_losses_right) if relevant_losses_right else 0
        
        return round(max(avg_loss_left, avg_loss_right), 4)

    df["label_noise_loss"] = df.apply(calculate_average_loss_per_node, axis=1)
    
    return df
