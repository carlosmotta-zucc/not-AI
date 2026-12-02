"""Extrair as respostas do modelo (seção 7.7).

    entrada do teste -> format_input -> Token IDs do prompt
      -> generate (gulosa, até 256 tokens, para no <|endoftext|>)
      -> só os tokens novos, cortados no <|endoftext|>
      -> texto, sem o cabeçalho "### Response:"

O modelo ajustado escreve, depois do prompt, "### Response:", a resposta e o
<|endoftext|> -- foi o que ele viu no treino. Extrair é jogar fora o prompt,
o cabeçalho e o marcador.

Uma diferença entre o generate do projeto e o do livro mora aqui. O do livro
(listing 5.4) para ANTES de anexar o eos; o da Sprint 4 o anexa e então para
(é o que mantém o lote retangular quando uma sequência termina antes das
outras). Decodificar a saída inteira, como o livro faz, deixaria o texto
"<|endoftext|>" colado ao fim de toda resposta -- e toda métrica que compara
a resposta com a referência pioraria por um artefato. Por isso a extração
trabalha nos Token IDs: corta no primeiro eos e só então decodifica.

Decodificar só os tokens novos dá o mesmo texto que o livro obtém fatiando
o texto inteiro (generated_text[len(input_text):]): o decode do BPE é a
concatenação dos bytes de cada token, e o prompt termina num caractere ASCII.
"""

import json
from pathlib import Path
from typing import Callable, NamedTuple, Sequence

import torch.nn as nn

from src.generation import SupportsTokenizer, generate, text_to_token_ids

from .data import END_OF_TEXT_ID, Entry, format_input

RESPONSE_MARKER = "### Response:"
RESPONSE_KEY = "model_response"

Logger = Callable[[str], None]


class ModelResponse(NamedTuple):
    """Uma resposta extraída.

    text: o texto da resposta, sem prompt, cabeçalho nem <|endoftext|>.
    stopped: True se o modelo gerou o <|endoftext|> antes do limite de tokens.
    new_tokens: tokens gerados até o eos (exclusive), ou até o limite.
    """

    text: str
    stopped: bool
    new_tokens: int


def extract_response(
    token_ids: Sequence[int],
    prompt_length: int,
    tokenizer: SupportsTokenizer,
    eos_id: int = END_OF_TEXT_ID,
    strip_marker: bool = True,
) -> ModelResponse:
    """Separa a resposta da saída do generate.

    Args:
        token_ids: o prompt seguido dos tokens gerados.
        prompt_length: quantos tokens são do prompt.
        tokenizer: o BPETokenizer.
        eos_id: o <|endoftext|>.
        strip_marker: tira o "### Response:", como a listing 7.9. O livro não
            tira na p. 228, onde mostra o modelo antes do ajuste.

    Returns:
        ModelResponse.
    """
    new_ids = list(token_ids[prompt_length:])
    stopped = eos_id in new_ids
    if stopped:
        new_ids = new_ids[: new_ids.index(eos_id)]

    text = tokenizer.decode(new_ids)
    if strip_marker:
        text = text.replace(RESPONSE_MARKER, "")
    return ModelResponse(text.strip(), stopped, len(new_ids))


def generate_response(
    model: nn.Module,
    tokenizer: SupportsTokenizer,
    entry: Entry,
    max_new_tokens: int = 256,
    eos_id: int = END_OF_TEXT_ID,
    strip_marker: bool = True,
) -> ModelResponse:
    """Responde a uma entrada: o corpo da listing 7.9.

    Args:
        model: o GPTModel (ajustado ou não).
        tokenizer: o BPETokenizer.
        entry: a entrada; só "instruction" e "input" são usados.
        max_new_tokens: limite da resposta; 256 no livro.
        eos_id: onde a geração para.
        strip_marker: ver extract_response.

    Returns:
        ModelResponse. Gulosa: a mesma entrada dá sempre a mesma resposta.
    """
    device = next(model.parameters()).device
    prompt_ids = text_to_token_ids(format_input(entry), tokenizer).to(device)
    generated = generate(model, prompt_ids, max_new_tokens, eos_id=eos_id)
    return extract_response(generated[0].tolist(), prompt_ids.shape[1], tokenizer, eos_id, strip_marker)


def generate_test_responses(
    model: nn.Module,
    tokenizer: SupportsTokenizer,
    entries: Sequence[Entry],
    max_new_tokens: int = 256,
    key: str = RESPONSE_KEY,
    log: Logger | None = None,
    log_every: int = 10,
    eos_id: int = END_OF_TEXT_ID,
) -> list[dict]:
    """Responde a todas as entradas -- a listing 7.9.

    Args:
        model, tokenizer, max_new_tokens, eos_id: como em generate_response.
        entries: as entradas do teste.
        key: onde a resposta vai em cada entrada; "model_response" no livro.
        log: recebe uma linha de progresso a cada log_every entradas.
        log_every: frequência do progresso.

    Returns:
        Cópias das entradas com três campos novos: `key` (o texto), e
        `key`_stopped e `key`_tokens (de ModelResponse), que as métricas usam
        para medir quantas respostas terminaram sozinhas.

    O livro escreve no próprio test_data; aqui as entradas originais não são
    tocadas, para o mesmo conjunto servir a dois modelos.
    """
    answered = []
    for i, entry in enumerate(entries, start=1):
        response = generate_response(model, tokenizer, entry, max_new_tokens, eos_id)
        answered.append(
            {
                **entry,
                key: response.text,
                f"{key}_stopped": response.stopped,
                f"{key}_tokens": response.new_tokens,
            }
        )
        if log is not None and (i % log_every == 0 or i == len(entries)):
            log(f"{i}/{len(entries)} respostas")
    return answered


def save_responses(path: str | Path, entries: Sequence[dict]) -> Path:
    """Grava as entradas com as respostas em JSON -- o instruction-data-with-response.json do livro.

    indent=4 como o livro; ensure_ascii=False para o arquivo ser legível com
    acentos e aspas tipográficas.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(entries), indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_responses(path: str | Path) -> list[dict]:
    """Lê o que save_responses gravou."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
