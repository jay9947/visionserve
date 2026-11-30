def predict(confidence):
    if not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence score")

    if confidence >= 0.8:
        return "Accepted"

    return "Human Review"
