
from src.FS1.feature_extraction import prepare_features
from src.FS1.sanity_check import verify_features
from src.FS1.classification import train_models
from src.FS1.clustering import run_clustering
from src.FS1.evaluation import evaluate


def main():
    print("A1: RAW 784 MNIST Pipeline")

    print("\n[1/5] Feature extraction")
    prepare_features()

    print("\n[2/5] Feature verification")
    verify_features()

    print("\n[3/5] Classification")
    train_models()

    print("\n[4/5] Clustering")
    run_clustering()

    print("\n[5/5] Evaluation")
    evaluate()

    print("\nPipeline completed.")


if __name__ == "__main__":
    main()
