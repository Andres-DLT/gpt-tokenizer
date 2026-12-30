# gpt-tokenizer

**[Comparar tokenizaciones](https://andres-dlt.github.io/gpt-tokenizer/)** · [Ficha en el portafolio](https://andres-dlt.github.io/?lang=es&q=gpt-tokenizer) · [English guide](README.en.md)

Escribe una palabra y vuelve a probarla con un espacio delante. El algoritmo parte de bytes y aplica fusiones aprendidas a pares consecutivos. El espacio puede formar parte de una unidad distinta, lo que explica por qué contar palabras no basta para estimar el número de tokens.

[Código](#guía-del-código) · [Inicio local](#instalación-y-pruebas) · [Uso](#uso) · [Archivos](#archivos)

Tokenizador BPE (*Byte Pair Encoding*) a nivel de bytes, al estilo de GPT, construido desde cero en Python.

Con los vocabularios oficiales de OpenAI produce **exactamente los mismos ids** que `tiktoken` para GPT-2 (`gpt2`), GPT-4 (`cl100k_base`) y GPT-4o (`o200k_base`).

**Demo en vivo: https://andres-dlt.github.io/gpt-tokenizer/**: el mismo `tokenizer.py` ejecutándose en el navegador con [Pyodide](https://pyodide.org). Puedes entrenar tu propio vocabulario y compararlo con el de GPT-4.

## Guía del código

El algoritmo BPE se implementa en [`tokenizer.py`](tokenizer.py). Prueba un texto con acentos en [`demo.py`](demo.py) y comprueba que se recupera al decodificarlo. Los casos de regresión están en [`test_tokenizer.py`](test_tokenizer.py) y la interfaz del navegador en [`web/`](web/).

### Comprobación práctica

Si la web muestra un vocabulario antiguo después de cambiar la muestra, vuelve a generar `_site` con [web/build.py](web/build.py) y sirve esa carpeta. Al comparar dos modelos, fija la misma entrada y el mismo vocabulario. Dos secuencias de identificadores distintas pueden reconstruir el mismo texto.

## Prueba guiada

Elige GPT-4 (`cl100k_base`) y escribe `Hello world` sin comillas. Debes obtener **[9906, 1917]**. El segundo token incluye el espacio. Quita ese espacio y compara la segmentación. La paridad se comprueba por vocabulario y texto en [las pruebas](test_tokenizer.py).

```mermaid
flowchart LR
  A["Texto UTF-8"] --> B["Bytes"] --> C["Fusiones BPE"] --> D["IDs"] --> E["Decodificación"]
```

## Cómo funciona

1. Se empieza con 256 tokens, uno por cada byte posible: cualquier texto en cualquier idioma se puede representar.
2. Se cuenta qué pareja de tokens consecutivos aparece más, se fusiona en un token nuevo (256, 257, …) y se repite.
3. **Codificar** = aplicar las fusiones en el orden en que se aprendieron. **Decodificar** = concatenar los bytes de cada token.

## Las tres clases de `tokenizer.py`

| Clase | Qué hace |
|---|---|
| `BasicTokenizer` | BPE puro sobre los bytes UTF-8. |
| `RegexTokenizer` | Como GPT-2/GPT-4: parte el texto con una expresión regular (palabras, números, signos, espacios) y solo fusiona dentro de cada trozo. Admite tokens especiales como `<|endoftext|>`. |
| `PretrainedTokenizer` | Carga el vocabulario oficial y tokeniza con nuestro propio BPE. Reconstruye las fusiones a partir de los rangos, porque el archivo de OpenAI no las guarda. `tiktoken` solo se usa para descargar ese archivo. |

## Uso

```python
from tokenizer import RegexTokenizer, PretrainedTokenizer

tok = RegexTokenizer()
tok.train(open("muestra.txt", encoding="utf-8").read(), vocab_size=512)
tok.register_special_tokens({"<|endoftext|>": 512})

ids = tok.encode("hola mundo<|endoftext|>", allowed_special="all")
print(ids, tok.decode(ids))

tok.save("mi_tokenizador")             # escribe mi_tokenizador.model y .vocab
tok2 = RegexTokenizer()
tok2.load("mi_tokenizador.model")

gpt4 = PretrainedTokenizer("cl100k_base")
print(gpt4.encode("La información del tokenizador"))
```

`allowed_special` funciona como en `tiktoken`: `"none_raise"` (por defecto, error si el texto contiene un token especial), `"none"`, `"all"` o un `set` con los permitidos.

## Instalación y pruebas

```bash
python -m venv .venv
.venv/Scripts/python -m pip install regex tiktoken   # en Linux/macOS: .venv/bin/python
.venv/Scripts/python test_tokenizer.py
.venv/Scripts/python demo.py
```

`regex` es necesario porque el módulo `re` estándar no admite `\p{L}` ni `\p{N}`. `tiktoken` solo hace falta para `PretrainedTokenizer` y para las pruebas de equivalencia con OpenAI.

## Archivos

- `tokenizer.py`: el tokenizador.
- `test_tokenizer.py`: pruebas, incluida la comparación con `tiktoken`.
- `demo.py`: entrena con `muestra.txt` y compara con GPT-4.
- `muestra.txt`: texto de ejemplo en español para entrenar.
- `web/index.html`: la demo web.
- `web/build.py`: prepara la web en `_site/` (página, tokenizador y vocabulario de GPT-4).
- `.github/workflows/pages.yml`: en cada push a `main` pasa las pruebas y despliega la demo en GitHub Pages.

Para ver la web en local:

```bash
.venv/Scripts/python web/build.py _site
.venv/Scripts/python -m http.server 8000 -d _site
```

## Créditos

La estructura y parte del código siguen a [minbpe](https://github.com/karpathy/minbpe) de
Andrej Karpathy. A diferencia de minbpe, aquí el tokenizador preentrenado sirve para GPT-2,
GPT-4 y GPT-4o, y hay una demo web.

## Licencia

MIT © 2026 Andres De La Torre F. Consulta [LICENSE](LICENSE). Parte del código viene de [minbpe](https://github.com/karpathy/minbpe); su aviso de licencia está en [NOTICE](NOTICE).
