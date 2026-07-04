# CIFAR-10 Source Notes

This repository does not commit CIFAR-10 binary batch files.

The expected local layout is:

```text
data/cifar10/cifar-10-batches-py/
  data_batch_1
  data_batch_2
  data_batch_3
  data_batch_4
  data_batch_5
  test_batch
  batches.meta
```

Recommended preparation:

```bash
python prepare_assets.py
```

That helper calls `torchvision.datasets.CIFAR10(..., download=True)` and leaves the files in the layout expected by `ver11r_easy_reproduce.ipynb`.

Official CIFAR-10 page:

```text
https://www.cs.toronto.edu/~kriz/cifar.html
```

Users should follow the original dataset citation and terms. This repository's MIT license covers only the repository code and documentation, not CIFAR-10 itself.
