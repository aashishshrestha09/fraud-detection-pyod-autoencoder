"""
Fraud Detection using PyOD AutoEncoder

Description:
This script implements a fraud detection system using AutoEncoder from the PyOD library.
The AutoEncoder is an unsupervised deep learning model that detects anomalies by
calculating reconstruction errors on the credit card transaction dataset.

"""

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from pyod.models.auto_encoder import AutoEncoder


class FraudDetectionAutoEncoder:
    """
    Fraud detection using PyOD AutoEncoder.
    """

    def __init__(self, contamination=0.001):
        """
        Initialize the FraudDetectionAutoEncoder.

        Args:
            contamination (float): Expected proportion of outliers in the dataset
        """
        self.model = AutoEncoder(contamination=contamination, verbose=1)
        self.scaler = StandardScaler()
        self.x_train = None
        self.x_test = None
        self.y_train = None
        self.y_test = None

    def load_and_prepare_data(self, filepath, test_size=0.3, random_state=42):
        """
        Load and prepare the credit card fraud dataset.

        Args:
            filepath (str): Path to the CSV file
            test_size (float): Proportion of dataset for testing
            random_state (int): Random seed for reproducibility

        Returns:
            tuple: x_train, x_test, y_train, y_test
        """
        print("=" * 70)
        print("LOADING AND PREPARING DATA")
        print("=" * 70)

        # Load the dataset
        print(f"\nLoading dataset from: {filepath}")
        df = pd.read_csv(filepath)

        # Display basic information
        print(f"\nDataset shape: {df.shape}")
        print(f"\nColumn names: {list(df.columns)}")
        print("\nFirst few rows:")
        print(df.head())

        # Check for missing values
        print(f"\nMissing values: {df.isnull().sum().sum()}")

        # Analyze class distribution
        if "Class" in df.columns:
            fraud_count = df["Class"].value_counts()
            print("\nClass distribution:")
            print(
                f"  Normal transactions (Class 0): {fraud_count[0]} ({fraud_count[0]/len(df)*100:.2f}%)"
            )
            print(
                f"  Fraudulent transactions (Class 1): {fraud_count[1]} ({fraud_count[1]/len(df)*100:.2f}%)"
            )

        # Separate features and target
        X = df.drop("Class", axis=1)
        y = df["Class"]

        # Split the data into training and testing sets
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"\nTraining set size: {self.x_train.shape}")
        print(f"Testing set size: {self.x_test.shape}")

        # Normalize the features
        print("\nNormalizing features using StandardScaler...")
        self.x_train = self.scaler.fit_transform(self.x_train)
        self.x_test = self.scaler.transform(self.x_test)

        print("Data preparation completed successfully!\n")

        return self.x_train, self.x_test, self.y_train, self.y_test

    def train_model(self):
        """
        Train the AutoEncoder model on the training data.
        """
        print("=" * 70)
        print("TRAINING AUTOENCODER MODEL")
        print("=" * 70)
        print("\nTraining AutoEncoder...")
        print("Model configuration:")
        print(f"  Contamination: {self.model.contamination}")
        print("\nTraining in progress...\n")

        # Fit the model
        self.model.fit(self.x_train)

        print("\nModel training completed!\n")

    def predict_and_evaluate(self):
        """
        Make predictions and evaluate model performance.

        Returns:
            tuple: (predictions, anomaly_scores, metrics_dict)
        """
        print("=" * 70)
        print("MAKING PREDICTIONS AND EVALUATING MODEL")
        print("=" * 70)

        # Get predictions (0 = normal, 1 = fraud)
        y_train_pred = self.model.predict(self.x_train)
        y_test_pred = self.model.predict(self.x_test)

        # Get anomaly scores (higher scores indicate more anomalous)
        test_scores = self.model.decision_function(self.x_test)

        print("\n--- TRAINING SET PERFORMANCE ---")
        print("\nClassification Report:")
        print(
            classification_report(
                self.y_train, y_train_pred, target_names=["Normal", "Fraud"]
            )
        )

        print("\n--- TESTING SET PERFORMANCE ---")
        print("\nClassification Report:")
        print(
            classification_report(
                self.y_test, y_test_pred, target_names=["Normal", "Fraud"]
            )
        )

        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_test_pred)
        print("\nConfusion Matrix:")
        print(f"  True Negatives:  {cm[0][0]}")
        print(f"  False Positives: {cm[0][1]}")
        print(f"  False Negatives: {cm[1][0]}")
        print(f"  True Positives:  {cm[1][1]}")

        # Calculate additional metrics
        roc_auc = roc_auc_score(self.y_test, test_scores)
        avg_precision = average_precision_score(self.y_test, test_scores)

        print(f"\nROC-AUC Score: {roc_auc:.4f}")
        print(f"Average Precision Score: {avg_precision:.4f}")

        # Calculate detection rate
        fraud_detected = cm[1][1]
        total_fraud = cm[1][0] + cm[1][1]
        detection_rate = fraud_detected / total_fraud * 100 if total_fraud > 0 else 0

        print(f"\nFraud Detection Rate: {detection_rate:.2f}%")
        print(f"Total fraudulent transactions in test set: {total_fraud}")
        print(f"Fraudulent transactions detected: {fraud_detected}\n")

        return (
            y_test_pred,
            test_scores,
            {
                "roc_auc": roc_auc,
                "avg_precision": avg_precision,
                "confusion_matrix": cm,
                "detection_rate": detection_rate,
            },
        )

    def visualize_results(self, scores, metrics):
        """
        Create visualizations for model performance.

        Args:
            scores: Anomaly scores
            metrics: Dictionary containing evaluation metrics
        """
        print("=" * 70)
        print("GENERATING VISUALIZATIONS")
        print("=" * 70)

        # Create a figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(
            "Fraud Detection AutoEncoder - Performance Analysis",
            fontsize=16,
            fontweight="bold",
        )

        # 1. Confusion Matrix Heatmap
        cm = metrics["confusion_matrix"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[0, 0],
            xticklabels=["Normal", "Fraud"],
            yticklabels=["Normal", "Fraud"],
        )
        axes[0, 0].set_title("Confusion Matrix", fontweight="bold")
        axes[0, 0].set_ylabel("True Label")
        axes[0, 0].set_xlabel("Predicted Label")

        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(self.y_test, scores)
        axes[0, 1].plot(
            fpr,
            tpr,
            color="darkorange",
            lw=2,
            label=f'ROC curve (AUC = {metrics["roc_auc"]:.4f})',
        )
        axes[0, 1].plot(
            [0, 1],
            [0, 1],
            color="navy",
            lw=2,
            linestyle="--",
            label="Random Classifier",
        )
        axes[0, 1].set_xlim([0.0, 1.0])
        axes[0, 1].set_ylim([0.0, 1.05])
        axes[0, 1].set_xlabel("False Positive Rate")
        axes[0, 1].set_ylabel("True Positive Rate")
        axes[0, 1].set_title("ROC Curve", fontweight="bold")
        axes[0, 1].legend(loc="lower right")
        axes[0, 1].grid(alpha=0.3)

        # 3. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(self.y_test, scores)
        axes[1, 0].plot(
            recall,
            precision,
            color="green",
            lw=2,
            label=f'PR curve (AP = {metrics["avg_precision"]:.4f})',
        )
        axes[1, 0].set_xlim([0.0, 1.0])
        axes[1, 0].set_ylim([0.0, 1.05])
        axes[1, 0].set_xlabel("Recall")
        axes[1, 0].set_ylabel("Precision")
        axes[1, 0].set_title("Precision-Recall Curve", fontweight="bold")
        axes[1, 0].legend(loc="lower left")
        axes[1, 0].grid(alpha=0.3)

        # 4. Anomaly Score Distribution
        normal_scores = scores[self.y_test == 0]
        fraud_scores = scores[self.y_test == 1]

        axes[1, 1].hist(
            normal_scores,
            bins=50,
            alpha=0.6,
            label="Normal",
            color="blue",
            density=True,
        )
        axes[1, 1].hist(
            fraud_scores, bins=50, alpha=0.6, label="Fraud", color="red", density=True
        )
        axes[1, 1].set_xlabel("Anomaly Score")
        axes[1, 1].set_ylabel("Density")
        axes[1, 1].set_title("Anomaly Score Distribution", fontweight="bold")
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)

        plt.tight_layout()

        # Save the figure
        output_path = "output/fraud_detection_results.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"\nVisualization saved to: {output_path}")

        # Display the plot
        plt.show()

        print("Visualization generation completed!\n")

    def generate_summary_report(self, metrics):
        """
        Generate a comprehensive summary report of the experiment.

        Args:
            metrics: Dictionary containing evaluation metrics
        """
        print("=" * 70)
        print("EXPERIMENT SUMMARY REPORT")
        print("=" * 70)

        print("\n--- MODEL CONFIGURATION ---")
        print("Algorithm: AutoEncoder (PyOD)")
        print(f"Contamination Rate: {self.model.contamination}")

        print("\n--- DATASET INFORMATION ---")
        print(f"Training Samples: {len(self.x_train)}")
        print(f"Testing Samples: {len(self.x_test)}")
        print(f"Number of Features: {self.x_train.shape[1]}")
        print(f"Fraud Cases (Train): {sum(self.y_train)}")
        print(f"Fraud Cases (Test): {sum(self.y_test)}")

        print("\n--- PERFORMANCE METRICS ---")
        print(f"ROC-AUC Score: {metrics['roc_auc']:.4f}")
        print(f"Average Precision Score: {metrics['avg_precision']:.4f}")
        print(f"Fraud Detection Rate: {metrics['detection_rate']:.2f}%")

        cm = metrics["confusion_matrix"]
        tn, fp, fn, tp = cm.ravel()

        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1_score:.4f}")

        print("\n--- KEY INSIGHTS ---")
        print(
            f"• The AutoEncoder successfully trained on {len(self.x_train)} transactions"
        )
        print(f"• Detected {tp} out of {tp + fn} fraudulent transactions in test set")
        print(f"• False positive rate: {fp / (fp + tn) * 100:.2f}%")
        print("• The model uses reconstruction error to identify anomalies")
        print("• Higher anomaly scores indicate higher likelihood of fraud")

        print("\n" + "=" * 70)
        print("EXPERIMENT COMPLETED SUCCESSFULLY!")
        print("=" * 70 + "\n")
