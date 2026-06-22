# ocr-pipeline

A compact OCR pipeline that reads short words from images. It pairs a CRNN
(convolutional layers followed by a recurrent head) with a CTC loss, so the
model learns to read variable length text without needing character level
bounding boxes. Everything runs offline on CPU, and the synthetic data is
generated on the fly, so there is nothing to download.

## What is inside

The pipeline has four small pieces that fit together.

A character set encoder reserves index 0 for the CTC blank and maps every real
character to an index starting at 1. It turns label strings into integer
sequences and back.

A synthetic generator renders short words into fixed height grayscale images
using a bundled PIL font. The rendering is deterministic, so the same word
always produces the same pixels. That determinism is what makes the
overfitting tests reliable.

The CRNN itself is a convolutional backbone that shrinks the image into a
sequence of feature columns, a two layer bidirectional LSTM that models left to
right context, and a linear layer that emits per timestep class logits. The
forward pass returns log probabilities shaped (time, batch, classes), which is
exactly what `torch.nn.CTCLoss` wants.

A greedy decoder turns those log probabilities back into text. It takes the
most likely class at each timestep, collapses runs of repeated classes, drops
the blank symbol, and maps the remaining indices to characters.

## How CTC fits in

CTC lets the network align an input of T feature columns to a shorter target
string on its own. During training the loss sums over every alignment that
collapses to the target, so you never label which column produced which letter.
A subtle point the tests exercise: a low CTC loss alone does not guarantee a
correct greedy read, because greedy decoding follows a single argmax path. The
distribution has to become peaky and well aligned before the argmax path
collapses to the right string, which is why the overfitting runs train long
enough to push the loss close to zero.

## Running the tests

```
python -m pytest tests/ -q
```

The behavior tests overfit a handful of synthetic words on CPU. One test checks
that the CTC loss falls from its early value to near zero. Another checks that
greedy decoding reads the memorized words back exactly, including a word with a
repeated letter, which forces the network to learn the blank between duplicate
characters.

## Files

```
src/charset.py     character to index encoding with a reserved CTC blank
src/synthetic.py   deterministic synthetic word image generator
src/model.py       the CRNN
src/decode.py      greedy CTC decoding
src/train.py       overfitting loop used by the tests
tests/             pytest behavior and unit tests
```

## Using it directly

```python
from src.train import overfit
from src.synthetic import make_dataset
from src.decode import greedy_decode
import torch

alphabet = "abcdefghijklmnopqrstuvwxyz"
words = ["cat", "dog", "bird"]

model, encoder, losses = overfit(words, alphabet, steps=800, lr=1e-3)
model.eval()

images, labels = make_dataset(words)
with torch.no_grad():
    log_probs = model(torch.from_numpy(images))
print(greedy_decode(log_probs, encoder))
```
