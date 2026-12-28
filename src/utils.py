import os
import sys

import numpy as np
import pandas as pd
import dill

from src.exception import CustomException
from sklearn.metrics import r2_score

from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import ParameterGrid


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models, params):

    try:

        report = {}

        for model_name, model in models.items():

            param_grid = params[model_name]

            total_combinations = len(ParameterGrid(param_grid))

            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grid,
                n_iter=min(20, total_combinations),
                scoring="r2",
                cv=5,
                verbose=1,
                n_jobs=1,
                random_state=42
            )

            # Hyperparameter tuning using training data
            search.fit(X_train, y_train)

            # Get the best model
            best_model = search.best_estimator_

            # Predict on test data
            y_test_pred = best_model.predict(X_test)

            # Calculate test R2 score
            test_model_score = r2_score(
                y_test,
                y_test_pred
            )

            report[model_name] = {
                "best_model": best_model,
                "best_params": search.best_params_,
                "cv_score": search.best_score_,
                "test_score": test_model_score
            }

            print(f"\nModel: {model_name}")
            print(f"Best Parameters: {search.best_params_}")
            print(f"CV R2 Score: {search.best_score_}")
            print(f"Test R2 Score: {test_model_score}")

        return report

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path , "rb") as file_obj:
            return dill.load(file_obj)

    except Exception as e:
        raise CustomException(e,sys)


    
    