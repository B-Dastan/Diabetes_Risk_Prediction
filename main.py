# main.py

from src.train import train_pipeline
from src.evaluate import evaluate_pipeline
from src.model import get_models


def main():
    (final_pipeline, X_train, Y_train, X_test,
     Y_test, preprocessor) = train_pipeline()

    models = get_models()

    evaluate_pipeline(final_pipeline, X_train, Y_train,
                      X_test, Y_test, preprocessor, models)


if __name__ == "__main__":
    main()
