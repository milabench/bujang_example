# bujang_example

Example jobs for [bujang](https://github.com/milabench/bujang).

## MNIST

`mnist/train.py` trains a small CNN on MNIST and writes its training data with `bujang.logs`, so the
**Overview** tab of the bujang job page can plot it:

```python
from bujang.logs import event

event("train", epoch=1, step=100, loss=0.42)   # one line of $BUJANG_OUTPUT_DIR/data.jsonl
```

```json
{"time": 1764597960.123, "type": "train", "data": {"epoch": 1, "step": 100, "loss": 0.42}}
```

| file (in `$BUJANG_OUTPUT_DIR`) | type | data |
|---|---|---|
| `data.jsonl` | `config` | the arguments, the device |
| | `progress` | `epoch`, `step`, `samples`, `total`, `seconds`, every `--progress-interval` s (10) |
| | `train` | `epoch`, `step`, `samples`, `loss` (average of the epoch), `lr` |
| | `test` | `epoch`, `loss`, `accuracy` |
| | `epoch` | `epoch`, `seconds`, `samples_per_second` |
| | `checkpoint` | `path`, `epoch` (with `--save-model`) |
| `log.jsonl` | `log` | the `logging` messages |

`$BUJANG_OUTPUT_DIR` (the job's `output/`) comes back to your machine with every sync: keep it to what
you want to look at there (data, plots, reports). Checkpoints and models go to the workspace,
`$BUJANG_WORKSPACE_DIR/checkpoints` by default (`--checkpoint-dir`): it stays on the cluster and the
steps of a pipeline share it.

Run it:

```bash
pip install torch torchvision argklass
pip install --no-deps "bujang>=0.1.13"   # bujang.logs needs the standard library only
python mnist/train.py --data ./data --epochs 1
```

On Mila, the bujang-mila example `mila_gpu_example.sh` (and the `mila_split_example` pipeline) clones
this repository, sets up the virtualenv and MNIST in the workspace of the run, and runs it.
