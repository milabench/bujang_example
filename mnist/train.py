"""MNIST on every visible GPU of the node (or the CPU), its data written for the job page by bujang.instrumentation.

    python mnist/train.py --data <folder with MNIST/raw> --epochs 1

Several GPUs: one process per GPU (DistributedDataParallel), --batch-size is per GPU. Every rank writes its own
files (data.<rank>.jsonl, log.<rank>.jsonl), or those of --log-ranks; the names below are those of a single process.

Writes to $BUJANG_OUTPUT_DIR (the current folder outside a bujang job), synced back to your machine:

* data.jsonl: the events plotted by the Overview tab of the job page
    - "config": the arguments, the device and the number of GPUs, once
    - "progress": epoch, global_current_step, global_total_step (the steps of the whole training), elapsed
      (seconds since it started), every --progress-interval seconds and after each epoch
    - "train":  epoch, step, samples, loss (the average of the epoch), lr, after each epoch
    - "test":   epoch, loss, accuracy, after each epoch
    - "epoch":  epoch, seconds, samples_per_second, after each epoch
    - "gpu": load, memory, temperature and power of each GPU, every second (with voir installed)
    - "rate", "span", "lap": the timings of each batch: its throughput, and the time spent waiting for it
      and working on it (TimedIterator), after each epoch, by rank 0; and a "span" per training epoch
      and one per validation, by every rank
* load.train.w<worker>.jsonl: the "span" events of the data loader workers (TimedDataset), by rank 0
* samples/*.png: images of the validation set to inspect, at the end: 3 the model gets right and at most 5 it
  gets wrong, their label and the prediction in their name
* log.jsonl: the logging messages, in the same format (the log view of the Overview tab)

With --save-model, the model goes to --checkpoint-dir, $BUJANG_WORKSPACE_DIR/checkpoints by default: the
workspace stays on the cluster (shared by the steps of a pipeline, never synced back), output/ is for
what you want on your machine. The "checkpoint" event says where it is.
"""

from __future__ import annotations

import logging
import math
import os
import socket
import sys
import time
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from argklass import ArgumentParser, argument
from bujang.instrumentation import TimedDataset, TimedIterator, event, setup_events, setup_jsonl
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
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
    """MNIST on every visible GPU (or the CPU), its training data written with bujang.instrumentation"""

    data_dir: str = argument("--data", default="data")  # folder holding MNIST/raw (downloaded there when missing)
    epochs: int = 1  # training epochs
    batch_size: int = 64  # training batch size, per GPU
    test_batch_size: int = 1000  # test batch size
    lr: float = 1.0  # learning rate of Adadelta
    gamma: float = 0.7  # learning rate decay per epoch
    progress_interval: float = 10.0  # seconds between two progress events
    dry_run: bool = False  # one batch per epoch, to check the setup
    save_model: bool = False  # save the model to --checkpoint-dir
    # where --save-model writes: the workspace, kept on the cluster (output/ is synced back)
    checkpoint_dir: str = os.path.join(os.environ.get("BUJANG_WORKSPACE_DIR") or ".", "checkpoints")
    trace_epochs: int = 3  # first epochs, whose batches are in the Gantt chart (the others: a bar for the epoch)
    log_ranks: str = "all"  # the ranks that write their data and logs: all, or comma separated ranks ("0", "0,3")
    seed: int = 1  # random seed
    workers: int = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))  # data loader workers, per GPU


def arguments(argv=None) -> Arguments:
    return ArgumentParser(dataclass=Arguments).parse_args(argv)


def setup_logging(args, rank, world):
    """The files of this rank, when it is one of --log-ranks: its events (data.<rank>.jsonl) and its messages
    (log.<rank>.jsonl; those of rank 0 also go to stderr, the job's log). The other ranks write nothing."""
    # mp.spawn does not set them: bujang names the files after the rank
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    root = logging.getLogger()
    if args.log_ranks != "all" and rank not in {int(r) for r in args.log_ranks.split(",")}:
        setup_events(os.devnull)
        root.addHandler(logging.NullHandler())
        return
    static = {"rank": rank} if world > 1 else None
    setup_events(static=static)
    setup_jsonl(static=static)
    if rank == 0:
        root.addHandler(logging.StreamHandler(sys.stderr))


def all_sum(tensor, world):
    """The sum of `tensor` over the ranks"""
    if world > 1:
        dist.all_reduce(tensor)
    return tensor


def total_steps(args, loader):
    """The steps of the whole training"""
    return args.epochs * (1 if args.dry_run else len(loader))


def train(args, model, device, loader, optimizer, epoch, step, world, started):
    """One epoch; its average loss in a "train" event. The losses stay on the device until the end
    of the epoch: one synchronization per epoch, not one per batch (``loss.item()``). A "progress"
    event every --progress-interval seconds says how far the training (since `started`) is, from counters
    only (no sync).
    The samples are those of all the GPUs."""
    model.train()
    losses = []
    samples = 0
    total = total_steps(args, loader)
    last = time.time()

    def progress(now):
        elapsed = now - started
        event("progress", epoch=epoch, global_current_step=step, global_total_step=total, elapsed=elapsed)
        log.info("epoch %d: step %d / %d (%.0f%%), %.1f s elapsed", epoch, step, total, 100 * step / total, elapsed)

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = F.nll_loss(model(data), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
        samples += len(data) * world
        step += 1
        now = time.time()
        if now - last >= args.progress_interval:
            last = now
            progress(now)
        if args.dry_run:
            break
    loss = all_sum(torch.stack(losses).mean(), world).item() / world
    progress(time.time())
    event("train", epoch=epoch, step=step, samples=samples, loss=loss, lr=optimizer.param_groups[0]["lr"])
    log.info("epoch %d: train loss %.4f at step %d", epoch, loss, step)
    return step, samples


@torch.no_grad()
def test(model, device, loader, epoch, world):
    """The loss and the accuracy on the whole validation set: each rank tests its part of it"""
    model.eval()
    loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    total = torch.tensor(len(loader.dataset), device=device)
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss += F.nll_loss(output, target, reduction="sum")
        correct += output.argmax(dim=1).eq(target).sum()
    total = all_sum(total, world).item()
    loss, correct = all_sum(loss, world).item() / total, all_sum(correct, world).item()
    event("test", epoch=epoch, loss=loss, accuracy=correct / total)
    log.info("epoch %d: test loss %.4f, accuracy %.2f%% (%d / %d)", epoch, loss, 100 * correct / total, correct, total)
    return loss


@torch.no_grad()
def save_samples(model, device, loader, correct=3, wrong=5):
    """Images of the validation set (the part of this rank) the model gets right, and wrong (at most that many of
    each), as samples/correct_1_label_7_predicted_7.png"""
    model.eval()
    folder = os.path.join(os.environ.get("BUJANG_OUTPUT_DIR") or ".", "samples")
    os.makedirs(folder, exist_ok=True)
    left = {"correct": correct, "wrong": wrong}
    saved = {"correct": 0, "wrong": 0}
    for data, target in loader:
        predictions = model(data.to(device)).argmax(dim=1).cpu()
        for image, label, predicted in zip(data, target.tolist(), predictions.tolist()):
            kind = "correct" if label == predicted else "wrong"
            if saved[kind] == left[kind]:
                continue
            saved[kind] += 1
            pixels = (image * 0.3081 + 0.1307).clamp(0, 1)  # the normalization of datasets_of, undone
            picture = transforms.functional.to_pil_image(pixels)
            name = f"{kind}_{saved[kind]}_label_{label}_predicted_{predicted}.png"
            # larger, the pixels kept sharp
            picture.resize((168, 168), resample=0).save(os.path.join(folder, name))
        if saved == left:
            break
    log.info("saved %d correct and %d wrong images in %s", saved["correct"], saved["wrong"], folder)


def datasets_of(args, download=False):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    return (
        datasets.MNIST(args.data_dir, train=True, download=download, transform=transform),
        datasets.MNIST(args.data_dir, train=False, transform=transform),
    )


def loaders_of(args, rank, world, device):
    """The data loaders: the training one (this rank's share of the batches, timed) and its sampler, the validation
    one (this rank's part of the set)"""
    train_set, test_set = datasets_of(args)
    log.info("data: %d training and %d test images in %s", len(train_set), len(test_set), args.data_dir)
    # the workers are kept: forking them again from every process at each epoch is slow with several GPUs
    loader_args = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    sampler = DistributedSampler(train_set, world, rank, seed=args.seed) if world > 1 else None
    steps = math.ceil(len(train_set) / (world * args.batch_size))  # of an epoch
    if rank == 0:
        # when the workers load the batches: of rank 0, as TimedIterator
        train_set = TimedDataset(train_set, max_spans=args.trace_epochs * math.ceil(steps / max(args.workers, 1)))
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, **loader_args
    )
    # every rank: they sum their batch sizes
    train_loader = TimedIterator(train_loader, device=device, max_spans=args.trace_epochs * steps)
    test_set = Subset(test_set, range(rank, len(test_set), world))
    test_loader = DataLoader(test_set, batch_size=args.test_batch_size, **loader_args)
    log.info("%d steps per epoch, batch size %d per GPU", len(train_loader), args.batch_size)
    return train_loader, sampler, test_loader


def save_model(args, net):
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    path = os.path.join(args.checkpoint_dir, "mnist_cnn.pt")
    torch.save(net.state_dict(), path)
    event("checkpoint", path=os.path.abspath(path), epoch=args.epochs)
    log.info("saved %s", path)


def run(rank, world, args, port):
    """The training of one process: the whole of it, or GPU `rank` of `world`"""
    setup_logging(args, rank, world)

    device = torch.device("cuda", rank) if torch.cuda.is_available() else torch.device("cpu")
    if world > 1:
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.manual_seed(args.seed + rank)

    gpu = torch.cuda.get_device_name() if device.type == "cuda" else ""
    event("config", **asdict(args), device=device.type, gpu=gpu, world_size=world)
    log.info("host %s, torch %s", socket.gethostname(), torch.__version__)
    if device.type == "cuda":
        log.info("%d GPU(s): %s", world, gpu)
    else:
        log.warning("no GPU visible: training on the CPU")

    train_loader, sampler, test_loader = loaders_of(args, rank, world, device)

    net = Net().to(device)
    model = DistributedDataParallel(net, device_ids=[rank]) if world > 1 else net
    optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)

    log.info("model: %s, %d parameters", type(net).__name__, sum(p.numel() for p in net.parameters()))
    log.info("training: %d epoch(s), %d steps", args.epochs, total_steps(args, train_loader))

    step = 0
    best = float("inf")
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        start = time.time()
        log.info("epoch %d / %d: start, lr %.4g", epoch, args.epochs, optimizer.param_groups[0]["lr"])
        step, samples = train(args, model, device, train_loader, optimizer, epoch, step, world, started)
        end = time.time()  # after the loss of the epoch is read: the GPU work is done
        seconds = end - start
        # the bar of the epoch in the Gantt chart, next to those of TimedIterator
        event("span", task="train", name="epoch", epoch=epoch, start=start, end=end, seconds=seconds)
        event("epoch", epoch=epoch, seconds=seconds, samples_per_second=samples / seconds)
        train_loader.record_lap("trained")
        log.info("epoch %d: trained in %.1f s, %.0f samples/s", epoch, seconds, samples / seconds)
        loss = test(net, device, test_loader, epoch, world)
        end, start = time.time(), end
        event("span", task="validation", name="epoch", epoch=epoch, start=start, end=end, seconds=end - start)
        train_loader.record_lap("tested")
        if loss > best:
            log.warning("epoch %d: the test loss is above the best one (%.4f > %.4f)", epoch, loss, best)
        best = min(best, loss)
        scheduler.step()

    log.info("done: %d steps in %.1f s, best test loss %.4f", step, time.time() - started, best)
    # shared files, not logs: written once
    if rank == 0:
        save_samples(net, device, test_loader)
        if args.save_model:
            save_model(args, net)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def main(argv=None):
    args = arguments(argv)
    datasets_of(args, download=True)  # once, before the processes start
    world = torch.cuda.device_count()
    if world > 1:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(run, args=(world, args, port), nprocs=world)
    else:
        run(0, 1, args, None)


if __name__ == "__main__":
    main()
