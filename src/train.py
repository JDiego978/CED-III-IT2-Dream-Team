"""Training routine shared by the neural models."""


def train_model(model, data, batch_size=32, epochs=30):
    """Train the model and return the loss/accuracy history."""
    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )
    return history.history
