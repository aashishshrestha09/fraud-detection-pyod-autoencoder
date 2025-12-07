"""
Entry point for Fraud Detection using PyOD AutoEncoder.
Runs the workflow using the dataset in data/ and writes outputs to output/.
"""

from .fraud_detection_autoencoder import FraudDetectionAutoEncoder


def main():
    DATA_FILE = "data/creditcard.csv"
    TEST_SIZE = 0.3
    RANDOM_STATE = 42
    CONTAMINATION = 0.001

    detector = FraudDetectionAutoEncoder(
        contamination=CONTAMINATION,
    )

    detector.load_and_prepare_data(
        filepath=DATA_FILE,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    detector.train_model()
    y_pred, scores, metrics = detector.predict_and_evaluate()
    detector.visualize_results(scores, metrics)
    detector.generate_summary_report(metrics)


if __name__ == "__main__":
    main()
