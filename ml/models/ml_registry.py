from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model._logistic import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.linear_model import PassiveAggressiveClassifier

def load_models(
    best_params: dict
) -> dict:
    svm_c = 1.0
    if best_params:
        svm_c = best_params["C"]

    return {
        "NaiveBayes": MultinomialNB(
            alpha=0.1,
        ),
        "LogisticRegression": LogisticRegression(
            C=5.0,
            # penalty="l2",
            # solver="liblinear",
            solver="saga",
            # max_iter=3000,
            max_iter=5000,
            # n_jobs=-1, # Use all available CPU cores
            n_jobs=1, # Use a single core to avoid issues with parallelism in some environments
            # class_weight="balanced",
            # random_state=42
        ),
        "LinearSVM": LinearSVC(
            C=svm_c,
            max_iter=5000,
        ),
        
        "MLP": MLPClassifier(
            # hidden_layer_sizes=(512, 256),
            hidden_layer_sizes=(256, 128),
            activation="relu",
            alpha=1e-4,
            learning_rate="adaptive",
            max_iter=50,
            # max_iter=100,
            early_stopping=True,
            validation_fraction=0.1
        ),

        "SGD": SGDClassifier(
            # loss="log",
            # tol=1e-3,
            loss="hinge",
            alpha=1e-5,
            max_iter=5000,
            # n_jobs=-1 # Use all available CPU cores
            n_jobs=1 # Use a single core to avoid issues with parallelism in some environments
        ),

        "PassiveAggressive": PassiveAggressiveClassifier(
            C=1.0,
            max_iter=5000,
            # tol=1e-3,
            # n_jobs=-1,
            # early_stopping=True,
            # validation_fraction=0.1
        ),

        # "DecisionTree": DecisionTreeClassifier(),
        # "RandomForest": RandomForestClassifier(
        #     n_estimators=300,
        #     n_jobs=-1
        # ),
        # "GradientBoosting": GradientBoostingClassifier(),
    }
