import logging
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from scipy.special import softmax
from sklearn.metrics import f1_score

from graph_augmentation import GraphAugmentation


class Trainer:
    def __init__(self, model):
        seed_val = 42

        self.batch_size = 32

        random.seed(seed_val)
        np.random.seed(seed_val)
        torch.manual_seed(seed_val)
        torch.cuda.manual_seed_all(seed_val)

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            logging.info(f"Using GPU:, {torch.cuda.get_device_name(0)}")
        else:
            logging.info("No GPU available")
            self.device = torch.device("cpu")

        self.model = model
        self.model.to(self.device)

        self.optimizer = AdamW(self.model.parameters(), lr=2e-5, eps=1e-8)

    def move_to_cuda_and_get_model_output(self, batch, train=False):
        input_ids = batch["input_ids"].to(self.device)
        token_type_ids = batch["token_type_ids"].to(self.device)
        labels = batch["labels"].to(self.device, dtype=torch.long)

        # forward pass
        if train:
            result, labels = self.model(input_ids=input_ids, token_type_ids=token_type_ids)
        else:
            with torch.no_grad():
                result = self.model(input_ids=input_ids, token_type_ids=token_type_ids)

        return result, labels

    def train(self, df_train):
        loss = CrossEntropyLoss()

        cols_left = ["left"]
        cols_right = ["right"]

        graph_augmentation = GraphAugmentation(
            df_train=df_train,
            cols_left=cols_left,
            cols_right=cols_right,
            label="label",
            skip_consistency_check=True
        )

        ############# initial training phase
        logging.info(f"======== Initial Training Phase ========")
        self.model.train()

        EPOCHS_INITIAL_TRAINING = 1
        for _ in range(EPOCHS_INITIAL_TRAINING):
            total_train_loss = 0
            for step, batch in enumerate(graph_augmentation.all_pairs_dataloader_for_initial_training()):
                all_logits = []
                all_labels = []

                if step % 40 == 0 and not step == 0:
                    logging.info(f"Step {step}")

                self.model.zero_grad()
                self.optimizer.zero_grad()

                input_ids = batch["input_ids"].to(self.device)
                token_type_ids = batch["token_type_ids"].to(self.device)
                labels = batch["labels"].to(self.device, dtype=torch.long)

                # forward pass
                outputs = self.model(input_ids=input_ids, token_type_ids=token_type_ids)

                logits = outputs["logits"]

                ce_loss = loss(logits, labels.to(self.device))

                total_train_loss += ce_loss.item()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                ce_loss.backward()
                self.optimizer.step()
                self.model.zero_grad()
                loss.zero_grad()

                raw_logits = logits.detach().to("cpu").numpy()
                softmaxed_logits = softmax(raw_logits, axis=1)

                all_logits.extend(softmaxed_logits[:, 1])

                # create integer labels for f1 score
                int_labels = labels.to("cpu").to(torch.int64)
                all_labels.extend(int_labels)

            avg_train_loss = total_train_loss / step


            # calculate f1 on training data
            thresholds = np.linspace(0, 1, num=50)

            def calc_func(e: float):
                predictions = [1 if x > e else 0 for x in all_logits]
                return f1_score(all_labels, predictions)

            results = np.array([calc_func(thresh) for thresh in thresholds])

            f1 = max(results)

            logging.info(f"\n\n  Average training loss: {avg_train_loss}")
            logging.info(f"F1 Score on train data: {round(f1,4)}")

        ################### hard examples training phase #####################
        logging.info(f"======== Starting hard examples training phase ========")

        self.model.eval()

        list_with_hardness = []

        with torch.no_grad():
            logging.info("feeding forward all pairs to determine the loss")
            for batch in graph_augmentation.all_pairs_dataloader():
                input_ids = []
                token_type_ids = []
                labels = []

                for left_index, right_index, label in batch:
                    current_input_ids, current_token_type_ids = graph_augmentation.construct_single_data_point(
                        left_index, right_index
                    )
                    input_ids.append(current_input_ids)
                    token_type_ids.append(current_token_type_ids)
                    labels.append(label)

                input_ids = torch.stack(input_ids)
                token_type_ids = torch.stack(token_type_ids)
                labels = torch.tensor(labels)

                input_ids = input_ids.to(self.device)
                token_type_ids = token_type_ids.to(self.device)
                labels = labels.to(self.device, dtype=torch.long)

                outputs = self.model(input_ids=input_ids, token_type_ids=token_type_ids)

                logits = outputs["logits"]

                ce_loss = F.cross_entropy(logits, labels, reduction="none")

                # put everything back together
                for i in range(0, len(batch)):
                    list_with_hardness.append((batch[i][0], batch[i][1], batch[i][2], ce_loss[i].detach().item()))

        # remove nodes that are likely label noise
        significant_nodes = GraphAugmentation.find_label_noise(
            list_with_hardness=list_with_hardness,
            threshold=graph_augmentation.label_noise_threshold,
            min_degree_to_consider=graph_augmentation.label_noise_min_degree
        )

        list_with_hardness_cleaned = [i for i in list_with_hardness if i[0] not in significant_nodes and i[1] not in significant_nodes]
        logging.info(f"Removed {len(list_with_hardness) - len(list_with_hardness_cleaned)} of {len(list_with_hardness)} entries")

        return list_with_hardness, significant_nodes
