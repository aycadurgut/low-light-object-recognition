"""Train Linear and RBF SVMs with the same settings for all five image versions."""

from sklearn.svm import LinearSVC, SVC

# C controls the penalty for training errors. Keep it fixed throughout the comparison.
C = 1.0
CLASSIFIERS = ["Linear SVM", "RBF SVM"]


def original_gamma(x_train):
    # Gamma controls how quickly the influence of an object decreases with distance.
    # Compute the usual "scale" value once per extractor on Original train + val.
    # Reuse that number for all four enhancements, even if their feature variance changes.
    variance = x_train.var()
    if variance == 0:
        return 1.0
    return 1.0 / (x_train.shape[1] * variance)


def train_and_predict(classifier, x_train, y_train, x_test, gamma):
    # Balanced weights give less frequent classes more influence during training.
    if classifier == "Linear SVM":
        # A linear SVM learns a separate linear score for each class.
        model = LinearSVC(C = C, class_weight = "balanced", dual = False, max_iter = 5000)
    elif classifier == "RBF SVM":
        # The RBF kernel uses distances between objects to learn curved boundaries.
        model = SVC(C = C, kernel = "rbf", gamma = gamma, class_weight = "balanced",
                    cache_size = 1000)
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    # Each call starts a new model. Test labels are used only when scoring predictions.
    model.fit(x_train, y_train)
    return model.predict(x_test)
