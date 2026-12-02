"""Avaliar as respostas (seção 7.8): métricas locais e, se houver, o juiz do livro.

No capítulo 6, avaliar era contar acertos: a classe certa é uma só. Aqui a
resposta é texto livre, e "The author of 'Pride and Prejudice' is Jane
Austen." está certa para a referência "Jane Austen.", embora as duas strings
sejam diferentes. Não existe uma conta exata para "responde certo"; o livro
lista três famílias de avaliação (p. 236): benchmarks de múltipla escolha
(MMLU), preferência humana (chatbot arena) e outro LLM como juiz (AlpacaEval).
Ele usa a terceira, com o Llama 3 de 8 B rodando no Ollama dando uma nota de
0 a 100 a cada resposta, com a resposta do dataset como referência.

Esta máquina não roda o Llama 3 (pede ~16 GB de RAM; há 15). Então a medida
principal do projeto são métricas que se calculam sem modelo nenhum,
comparando palavras da resposta com as da referência:

- acerto exato (exact match): as duas iguais depois de normalizar
  (minúsculas, sem pontuação, sem artigos -- a normalização do SQuAD). Severa:
  a resposta do Jane Austen acima vale 0.
- revocação de palavras: que fração das palavras da referência aparece na
  resposta. Dá 1 à resposta do Jane Austen; não pune resposta prolixa.
- F1 de palavras: média harmônica entre a revocação e a precisão (fração das
  palavras da resposta que estão na referência), contando repetições -- a
  métrica de resposta curta do SQuAD.
- ROUGE-L: a mesma média harmônica, mas sobre a maior subsequência comum de
  palavras, que respeita a ordem.

O que nenhuma das quatro vê: sinônimos e paráfrases ("quick" x "fast") são
erro; uma palavra decisiva errada ("cumulus" no lugar de "cumulonimbus") custa
o mesmo que um artigo. Por isso o projeto mantém o juiz do livro implementado
(query_ollama, judge_responses), para rodar onde houver Ollama, e lê as
respostas também uma a uma.

O juiz fala com o Ollama pela API HTTP, com urllib (como a listing 7.10): sem
dependência nova. A verificação de que ele está no ar é um GET em /api/tags,
e não a lista de processos do psutil que o livro usa.
"""

import json
import re
import string
import urllib.error
import urllib.request
from collections import Counter
from typing import Callable, NamedTuple, Sequence

from .data import Entry, format_input
from .responses import RESPONSE_KEY

# --- Métricas locais ---------------------------------------------------------

# Aspas e travessões tipográficos também são pontuação: o dataset tem os dois tipos.
_PUNCTUATION = set(string.punctuation) | set("‘’“”–—…")
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_words(text: str) -> list[str]:
    """Minúsculas, sem pontuação, sem artigos, separado por espaço -- a normalização do SQuAD.

    "The meal is cooked by the chef." -> ["meal", "is", "cooked", "by", "chef"].
    """
    text = text.lower()
    text = "".join(" " if char in _PUNCTUATION else char for char in text)
    text = _ARTICLES.sub(" ", text)
    return text.split()


def exact_match(prediction: str, reference: str) -> bool:
    """As duas iguais depois de normalizar."""
    return normalize_words(prediction) == normalize_words(reference)


class OverlapScores(NamedTuple):
    precision: float
    recall: float
    f1: float


def _harmonic(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _overlap_scores(common: int, predicted: int, expected: int) -> OverlapScores:
    if predicted == 0 or expected == 0:
        # Duas vazias concordam; só uma vazia, nada em comum.
        value = float(predicted == expected)
        return OverlapScores(value, value, value)
    precision = common / predicted
    recall = common / expected
    return OverlapScores(precision, recall, _harmonic(precision, recall))


def word_overlap(prediction: str, reference: str) -> OverlapScores:
    """Precisão, revocação e F1 de palavras, contando repetições (o F1 do SQuAD).

    Ex.: resposta "The meal is prepared every day by the chef." contra
    "The meal is cooked by the chef every day.": 6 das 7 palavras
    normalizadas em comum dos dois lados -> precisão = revocação = F1 = 6/7.
    """
    predicted = normalize_words(prediction)
    expected = normalize_words(reference)
    common = sum((Counter(predicted) & Counter(expected)).values())
    return _overlap_scores(common, len(predicted), len(expected))


def longest_common_subsequence(a: Sequence[str], b: Sequence[str]) -> int:
    """Tamanho da maior subsequência comum (não precisa ser contígua), por programação dinâmica.

    Uma linha da tabela por vez: O(len(a) * len(b)) de tempo, O(len(b)) de memória.
    """
    previous = [0] * (len(b) + 1)
    for item in a:
        current = [0]
        for j, other in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if item == other else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> OverlapScores:
    """ROUGE-L: precisão, revocação e F1 sobre a maior subsequência comum de palavras.

    No mesmo exemplo de word_overlap, a ordem muda ("every day" antes ou
    depois de "by chef"): a maior subsequência comum tem 4 palavras ("meal
    is by chef" ou "meal is every day") e o F1 cai para 4/7, enquanto o F1
    de palavras, que ignora a ordem, fica em 6/7.
    """
    predicted = normalize_words(prediction)
    expected = normalize_words(reference)
    common = longest_common_subsequence(predicted, expected)
    return _overlap_scores(common, len(predicted), len(expected))


class ResponseScore(NamedTuple):
    """As métricas de uma resposta."""

    exact: bool
    precision: float
    recall: float
    f1: float
    rouge_l: float
    words: int


def score_response(prediction: str, reference: str) -> ResponseScore:
    overlap = word_overlap(prediction, reference)
    return ResponseScore(
        exact=exact_match(prediction, reference),
        precision=overlap.precision,
        recall=overlap.recall,
        f1=overlap.f1,
        rouge_l=rouge_l(prediction, reference).f1,
        words=len(normalize_words(prediction)),
    )


class ResponseSummary(NamedTuple):
    """As métricas de um conjunto de respostas, em médias (frações entre 0 e 1)."""

    count: int
    exact_match: float
    precision: float
    recall: float
    f1: float
    rouge_l: float
    stopped: float  # fração que terminou no <|endoftext|>; NaN se não registrado
    mean_words: float
    mean_reference_words: float


def score_responses(
    entries: Sequence[dict],
    key: str = RESPONSE_KEY,
) -> tuple[list[ResponseScore], ResponseSummary]:
    """Métricas de cada resposta e as médias do conjunto.

    Args:
        entries: entradas com a referência em "output" e a resposta em `key`
            (as de generate_test_responses).
        key: o campo da resposta.

    Returns:
        (uma ResponseScore por entrada, na mesma ordem; o resumo).

    Raises:
        ValueError: nenhuma entrada.
    """
    if not entries:
        raise ValueError("nenhuma resposta para avaliar")

    scores = [score_response(entry[key], entry["output"]) for entry in entries]
    n = len(scores)

    def mean(values) -> float:
        values = list(values)
        return sum(values) / len(values)

    stopped_key = f"{key}_stopped"
    stopped = (
        mean(float(entry[stopped_key]) for entry in entries)
        if all(stopped_key in entry for entry in entries)
        else float("nan")
    )
    summary = ResponseSummary(
        count=n,
        exact_match=mean(float(s.exact) for s in scores),
        precision=mean(s.precision for s in scores),
        recall=mean(s.recall for s in scores),
        f1=mean(s.f1 for s in scores),
        rouge_l=mean(s.rouge_l for s in scores),
        stopped=stopped,
        mean_words=mean(s.words for s in scores),
        mean_reference_words=mean(len(normalize_words(entry["output"])) for entry in entries),
    )
    return scores, summary


# --- O juiz do livro: outro LLM, pelo Ollama ----------------------------------

OLLAMA_URL = "http://localhost:11434"
JUDGE_MODEL = "llama3"
# As opções da listing 7.10, para respostas tão determinísticas quanto o
# Ollama permite (o livro avisa que ele não é totalmente determinístico).
JUDGE_OPTIONS = {"seed": 123, "temperature": 0, "num_ctx": 2048}


def ollama_available(base_url: str = OLLAMA_URL, timeout: float = 2.0) -> bool:
    """O servidor do Ollama responde? GET em /api/tags, que lista os modelos baixados."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def ollama_models(base_url: str = OLLAMA_URL, timeout: float = 5.0) -> list[str]:
    """Nomes dos modelos baixados no Ollama (ex.: "llama3:latest")."""
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as response:
        return [model["name"] for model in json.loads(response.read().decode("utf-8"))["models"]]


def query_ollama(
    prompt: str,
    model: str = JUDGE_MODEL,
    base_url: str = OLLAMA_URL,
    options: dict | None = None,
    timeout: float = 300.0,
) -> str:
    """Manda um prompt ao modelo do Ollama e devolve a resposta -- o query_model da listing 7.10.

    Args:
        prompt: a mensagem do usuário.
        model: o modelo no Ollama ("llama3" no livro; "phi3" cabe em ~8 GB).
        base_url: onde o Ollama escuta.
        options: opções de geração; None usa JUDGE_OPTIONS.
        timeout: segundos de espera pela resposta inteira.

    Returns:
        O texto da resposta. O Ollama devolve uma linha JSON por pedaço
        (streaming); os pedaços são juntados, como no livro.
    """
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "options": JUDGE_OPTIONS if options is None else options,
        }
    ).encode("utf-8")
    request = urllib.request.Request(f"{base_url}/api/chat", data=payload, method="POST")
    request.add_header("Content-Type", "application/json")

    pieces = []
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            line = line.strip()
            if line:
                pieces.append(json.loads(line.decode("utf-8"))["message"]["content"])
    return "".join(pieces)


def judge_prompt(entry: Entry, key: str = RESPONSE_KEY) -> str:
    """O prompt da listing 7.11, palavra por palavra."""
    return (
        f"Given the input `{format_input(entry)}` "
        f"and correct output `{entry['output']}`, "
        f"score the model response `{entry[key]}`"
        f" on a scale from 0 to 100, where 100 is the best score. "
        f"Respond with the integer number only."
    )


def parse_score(text: str) -> int | None:
    """A nota de 0 a 100, se o juiz respondeu só o número; None caso contrário.

    O livro faz int(score) e descarta o que não converter. Aqui também se
    descarta o inteiro fora de 0..100, que o int() aceitaria.
    """
    text = text.strip()
    if not re.fullmatch(r"\d{1,3}", text):
        return None
    value = int(text)
    return value if value <= 100 else None


class JudgeResult(NamedTuple):
    """As notas do juiz: uma por entrada (None onde não deu para ler) e o resumo."""

    model: str
    scores: list[int | None]
    raw: list[str]

    @property
    def valid(self) -> list[int]:
        return [score for score in self.scores if score is not None]

    @property
    def mean(self) -> float:
        return sum(self.valid) / len(self.valid) if self.valid else float("nan")


def judge_responses(
    entries: Sequence[dict],
    key: str = RESPONSE_KEY,
    model: str = JUDGE_MODEL,
    query: Callable[[str, str], str] | None = None,
) -> JudgeResult:
    """Nota de 0 a 100 para cada resposta -- o generate_model_scores da listing 7.11.

    Args:
        entries: entradas com "output" e a resposta em `key`.
        key: o campo da resposta.
        model: o modelo juiz no Ollama.
        query: quem responde ao prompt, (prompt, modelo) -> texto; None usa
            query_ollama. Existe para os testes não precisarem do Ollama.

    Returns:
        JudgeResult com as notas, inclusive as que falharam (None), e o texto
        cru de cada resposta do juiz.
    """
    if query is None:
        query = lambda prompt, judge: query_ollama(prompt, judge)  # noqa: E731
    raw = [query(judge_prompt(entry, key), model) for entry in entries]
    return JudgeResult(model, [parse_score(text) for text in raw], raw)
