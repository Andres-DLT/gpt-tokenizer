# GPT Tokenizer

[Open the live site](https://andres-dlt.github.io/gpt-tokenizer/) · [Documentación en español](README.md) · [Portfolio](https://andres-dlt.github.io/?lang=en)

Explore why a tiny change to a string can change its token count, IDs and boundaries.

## Try it

Choose `cl100k_base` and enter `Hello world`. Expect `[9906, 1917]`. The space belongs to the second token. Compare the result with `Helloworld` and then try punctuation or accented characters.

## How it works

Byte pair encoding starts with bytes and merges adjacent units according to learned ranks. A common sequence may take a single ID while a rare one takes several. Token counts depend on the vocabulary, so use the same encoding when comparing implementations.

## Verify locally

In a Python 3 virtual environment, run `python -m pip install regex tiktoken` and `python test_tokenizer.py`. The reference comparison checks the actual IDs. A round trip alone could hide an incompatible ID mapping.

## Read the source

- [`tokenizer.py`](tokenizer.py)
- [`demo.py`](demo.py)
- [`test_tokenizer.py`](test_tokenizer.py)
- [`web/build.py`](web/build.py)
