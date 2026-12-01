"""MNIST on one GPU (or the CPU), its training data written with bujang.logs for the job page.

    python mnist/train.py --data <folder with MNIST/raw> --epochs 1

Writes to $BUJANG_OUTPUT_DIR (the current folder outside a bujang job), synced back to your machine:

* data.jsonl: the events plotted by the Overview tab of the job page
    - "config": the arguments and the device, once
    - "progress": epoch, step, samples, total, seconds, every --progress-interval seconds
    - "train":  epoch, step, samples, loss (the average of the epoch), lr, after each epoch
    - "test":   epoch, loss, accuracy, after each epoch
    - "epoch":  epoch, seconds, samples_per_second, after each epoch
* log.jsonl: the logging messages, in the same format

With --save-model, the model goes to --checkpoint-dir, $BUJANG_WORKSPACE_DIR/checkpoints by default: the
workspace stays on the cluster (shared by the steps of a pipeline, never synced back), output/ is for
what you want on your machine. The "checkpoint" event says where it is.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from argklass import ArgumentParser, argument
from bujang.logs import event, setup_jsonl
from torch import nn
from torch.optim.lr_scheduler import StepLR
from torchvision import datasets, transforms

log = logging.getLogger("mnist")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(self.dropout1(x), 1)
        x = self.dropout2(F.relu(self.fc1(x)))
        return F.log_softmax(self.fc2(x), dim=1)


@dataclass
class Arguments:
    """MNIST on one GPU (or the CPU), its training data written with bujang.logs"""

    data_dir: str = argument("--data", default="data")  # folder holding MNIST/raw (downloaded there when missing)
    epochs: int = 1  # training epochs
    batch_size: int = 64  # training batch size
    test_batch_size: int = 1000  # test batch size
    lr: float = 1.0  # learning rate of Adadelta
    gamma: float = 0.7  # learning rate decay per epoch
    progress_interval: float = 10.0  # seconds between two progress events
    dry_run: bool = False  # one batch per epoch, to check the setup
    save_model: bool = False  # save the model to --checkpoint-dir
    # where --save-model writes: the workspace, kept on the cluster (output/ is synced back)
    checkpoint_dir: str = os.path.join(os.environ.get("BUJANG_WORKSPACE_DIR") or ".", "checkpoints")
    seed: int = 1  # random seed
    workers: int = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))  # data loader workers


def arguments(argv=None) -> Arguments:
    return ArgumentParser(dataclass=Arguments).parse_args(argv)


def train(args, model, device, loader, optimizer, epoch, step):
    """One epoch; its average loss in a "train" event. The losses stay on the device until the end
    of the epoch: one synchronization per epoch, not one per batch (``loss.item()``). A "progress"
    event every --progress-interval seconds says how far the epoch is, from counters only (no sync)."""
    model.train()
    losses = []
    samples = 0
    total = len(loader.dataset)
    start = last = time.time()
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = F.nll_loss(model(data), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
        samples += len(data)
        step += 1
        now = time.time()
        if now - last >= args.progress_interval:
            last = now
            event("progress", epoch=epoch, step=step, samples=samples, total=total, seconds=now - start)
        if args.dry_run:
            break
    event(
        "train",
        epoch=epoch,
        step=step,
        samples=samples,
        loss=torch.stack(losses).mean().item(),
        lr=optimizer.param_groups[0]["lr"],
    )
    return step, samples


@torch.no_grad()
def test(model, device, loader, epoch):
    model.eval()
    loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss += F.nll_loss(output, target, reduction="sum")
        correct += output.argmax(dim=1).eq(target).sum()
    total = len(loader.dataset)
    loss, correct = loss.item() / total, correct.item()
    event("test", epoch=epoch, loss=loss, accuracy=correct / total)


def main(argv=None):
    args = arguments(argv)
    # the messages to log.jsonl and, readable, to stderr (the job's log)
    setup_jsonl()
    logging.getLogger().addHandler(logging.StreamHandler(sys.stderr))

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    event(
        "config", **asdict(args), device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else ""
    )

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_set = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(args.data_dir, train=False, transform=transform)
    loader_args = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, **loader_args)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.test_batch_size, **loader_args)

    model = Net().to(device)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)

    step = 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        step, samples = train(args, model, device, train_loader, optimizer, epoch, step)
        seconds = time.time() - start  # after the loss of the epoch is read: the GPU work is done
        event("epoch", epoch=epoch, seconds=seconds, samples_per_second=samples / seconds)
        test(model, device, test_loader, epoch)
        scheduler.step()

    if args.save_model:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        path = os.path.join(args.checkpoint_dir, "mnist_cnn.pt")
        torch.save(model.state_dict(), path)
        event("checkpoint", path=os.path.abspath(path), epoch=args.epochs)
        log.info("saved %s", path)


if __name__ == "__main__":
    main()
