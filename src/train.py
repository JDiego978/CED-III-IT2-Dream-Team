"""Training routine shared by the neural models."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

from keras.callbacks import EarlyStopping


def train_model(model, data, batch_size=32, epochs=30, patience=5):
    """Train with early stopping and return the loss/accuracy history."""
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )
    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=0,
    )
    return history.history
