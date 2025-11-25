import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from tqdm import tqdm  # <--- 1. Import tqdm

import matplotlib.pyplot as plt

from tqdm import trange
from functools import partial


class LSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        # One linear that produces all 4 gates at once:
        # [x_t, h_{t-1}] -> (4* hidden_size)

        self.xh_to_gates = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def __call__(self, x_t, state):
        """
        x_t: (B, input_size)
        state: tulpe(h,c) where each is (B, hidden_size)
        """
        h_prev, c_prev = state

        # Concatenate input and previous hidden

        xh = mx.concatenate([x_t, h_prev], axis=-1)

        gates = self.xh_to_gates(xh)
        i, f, o, g = mx.split(gates, 4, axis=-1)

        i = mx.sigmoid(i)  # input gate
        f = mx.sigmoid(f)  # forget gate
        o = mx.sigmoid(o)  # output gate
        g = mx.tanh(g)  # candidate

        c_t = f * c_prev + i * g
        h_t = o * mx.tanh(c_t)

        return h_t, c_t


class LSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = LSTMCell(input_size, hidden_size)

    def __call__(self, x, state=None):
        """
        x: (B, T, input_size)
        state: optional (h0, c0) each (B, hidden_size)
        returns:
            outputs: (B, T, hidden_size)
            final_state: (hT, cT)
        """

        B, T, _ = x.shape

        if state is None:
            h = mx.zeros((B, self.hidden_size))
            c = mx.zeros((B, self.hidden_size))

        else:
            h, c = state

        outputs = []

        for t in range(T):
            h, c = self.cell(x[:, t, :], (h, c))
            outputs.append(h)

        outputs = mx.stack(outputs, axis=1)
        return outputs, (h, c)


class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, output_size=1):
        super().__init__()
        self.lstm = LSTM(input_size, hidden_size)
        self.head = nn.Linear(hidden_size, output_size)

    def __call__(self, x):
        seq_out, _ = self.lstm(x)  # (B, T, hidden)
        last_h = seq_out[:, -1, :]  # (B, hidden)
        return self.head(last_h)  # (B, output)


def make_dataset(n_samples=2000, seq_len=50):
    xs, ys = [], []

    # 2. Wrap range() with tqdm()
    for _ in tqdm(range(n_samples), desc="Generating Data"):
        phase = np.random.rand() * 2 * np.pi
        freq = np.random.uniform(0.5, 1.5)

        # Fixed typo: linespace -> linspace
        t = np.linspace(0, 2 * np.pi, seq_len + 1)

        signal = np.sin(freq * t + phase)
        xs.append(signal[:-1, None])
        ys.append(signal[-1])

    X = mx.array(np.stack(xs)).astype(mx.float32)
    y = mx.array(np.array(ys)[:, None]).astype(mx.float32)

    # Note: You calculated 'y' above but were returning the list 'ys'.
    # I updated this to return the MLX array 'y' which is likely what you want.
    return X, y


# Run it
print("Creating Training Set...")
X_train, y_train = make_dataset(n_samples=2000)

print("Creating Test Set...")
X_test, y_test = make_dataset(n_samples=400)


def batch_iterate(batch_size, X, y):
    perm = np.random.permutation(X.shape[0])
    for s in range(0, X.shape[0], batch_size):
        ids = mx.array(perm[s : s + batch_size], dtype=mx.int32)
        Xb = mx.take(X, ids, axis=0)
        yb = mx.take(y, ids, axis=0)
        yield Xb, yb


train_losses = []
test_losses = []

# ... (Assuming LSTMForecaster, X_train, y_train, X_test, y_test,
#      and a working batch_iterate are already defined) ...

model = LSTMForecaster(hidden_size=64)
mx.eval(model.parameters())

optimizer = optim.Adam(learning_rate=1e-3)


def loss_fn(model, X, y):
    preds = model(X)
    return mx.mean((preds - y) ** 2)


loss_and_grad = nn.value_and_grad(model, loss_fn)

# ---- compiled step setup ----
state = [model.state, optimizer.state]


@partial(mx.compile, inputs=state, outputs=state)
def step(Xb, yb):
    loss, grads = loss_and_grad(model, Xb, yb)
    optimizer.update(model, grads)
    return loss


# -----------------------------

num_epochs = 1000
batch_size = 1028

pbar = trange(num_epochs, desc="Training LSTM", unit="epoch")

for epoch in pbar:
    running = 0.0
    n_batches = 0

    for Xb, yb in batch_iterate(batch_size, X_train, y_train):
        loss = step(Xb, yb)

        # materialize the compiled updates + loss
        mx.eval(state, loss)

        running += loss.item()
        n_batches += 1

    current_train_loss = running / max(n_batches, 1)

    current_test_loss = loss_fn(model, X_test, y_test)
    mx.eval(current_test_loss)

    train_losses.append(current_train_loss)
    test_losses.append(current_test_loss.item())

    pbar.set_postfix(
        {
            "current_train_loss": f"{current_train_loss:.5f}",
            "current_test_loss": f"{current_test_loss.item():.5f}",
        }
    )


plt.figure(figsize=(10, 6))

# Plot training and validation loss
plt.plot(train_losses, label="Training Loss", color="blue")
plt.plot(test_losses, label="Test Loss", color="orange")

# Formatting
plt.title("Loss Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(-0.6, 0.6)
plt.xlim(-1, 50)

plt.show()
