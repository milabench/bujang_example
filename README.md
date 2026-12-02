# bujang_example

Example jobs for [bujang](https://github.com/milabench/bujang).

## MNIST

`mnist/train.py` trains a small CNN on MNIST, on every visible GPU of the node (one process per GPU, the batch
size is per GPU) or the CPU, and writes its training data with `bujang.instrumentation`, so the
**Overview** tab of the bujang job page can plot it:

```python
from bujang.instrumentation import event

event("train", epoch=1, step=100, loss=0.42)   # one line of $BUJANG_OUTPUT_DIR/data.jsonl
```

```json
{"time": 1764597960.123, "type": "train", "data": {"epoch": 1, "step": 100, "loss": 0.42}}
```

With several GPUs every rank writes its own files, `data.<rank>.jsonl` and `log.<rank>.jsonl`, with `rank` in the
`data` of their lines; `--log-ranks 0` (or `0,3`) keeps those of some ranks only. The timings (`rate`, `span`, `lap`) are
those of rank 0.

| file (in `$BUJANG_OUTPUT_DIR`) | type | data |
|---|---|---|
| `data.jsonl` | `config` | the arguments, the device, `world_size` (GPUs) |
| | `progress` | `epoch`, `global_current_step`, `global_total_step` (of the whole training), `elapsed` (s), every `--progress-interval` s (10) and after each epoch |
| | `train` | `epoch`, `step`, `samples`, `loss` (average of the epoch), `lr` |
| | `test` | `epoch`, `loss`, `accuracy` |
| | `epoch` | `epoch`, `seconds`, `samples_per_second` |
| | `checkpoint` | `path`, `epoch` (with `--save-model`) |
| | `gpu` | `device`, `load`, `memory_used`, `memory_total`, `temperature`, `power`, every second (with voir) |
| | `rate` | `batch`, `rate` (items/s), `batch_size`, `elapsed`, `start`, `end`, each batch |
| | `span` | `name` (`init`, `next`, `work`), `batch`, `start`, `end`, `seconds`: where the time goes; those of the batches for the first `--trace-epochs` epochs (3). And `epoch`, a training epoch and a validation (`task`, `epoch`), by every rank |
| | `lap` | `name`, `at`, `elapsed` |
| `load.train.w<worker>.jsonl` | `span` | `name` (`load`), `worker`, `start`, `end`: the batches made by the data loader workers |
| `samples/*.png` | | images of the validation set: 3 correct and at most 5 wrong ones, the label and the prediction in the name |
| `log.jsonl` | `log` | the `logging` messages |

`$BUJANG_OUTPUT_DIR` (the job's `output/`) comes back to your machine with every sync: keep it to what
you want to look at there (data, plots, reports). Checkpoints and models go to the workspace,
`$BUJANG_WORKSPACE_DIR/checkpoints` by default (`--checkpoint-dir`): it stays on the cluster and the
steps of a pipeline share it.

Run it:

```bash
pip install torch torchvision argklass "voir[cuda]"   # voir: the GPU monitoring, optional
pip install --no-deps "bujang>=0.1.16"   # bujang.instrumentation needs the standard library only
python mnist/train.py --data ./data --epochs 1
```

The bujang-mila example `mnist_example.sh`, the same script on every cluster, clones this repository,
sets up the virtualenv and MNIST in the workspace of the run, and runs it.
