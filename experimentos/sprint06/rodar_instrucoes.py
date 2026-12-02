"""Roda o Entregável 5 inteiro, em ordem, para deixar a máquina trabalhando.

São os três scripts do fine-tuning por instruções, um depois do outro:

1. livro_instrucoes.py        L9-L14: o capítulo 7 refeito e o fine-tuning do livro (~1 h 30)
2. instrucao_experimentos.py  I1-I2: antes x depois e a máscara da instrução (~1 h 30)
3. avaliacao_instrucoes.py    I3-I4: as métricas das respostas (segundos)

Cada passo escreve a saída na tela e em experimentos/logs/e5-<script>.log. Se
um falhar, os seguintes não rodam: o 2 depende do modelo que o 1 grava, e o 3
das respostas dos dois. Para retomar do meio sem refazer o que já terminou:

    python experimentos/sprint06/rodar_instrucoes.py --a-partir-de 2

O fine-tuning do GPT-2 medium treina os 406 M de pesos em CPU e pede ~10 GB
de RAM livre. Com menos, o Linux mata o processo e o Windows passa a usar o
disco como memória e fica muitas vezes mais lento; o script avisa no começo.
No Windows, ele também impede a suspensão do computador enquanto roda (a tela
pode apagar).

Uso:
    python experimentos/sprint06/rodar_instrucoes.py
    python experimentos/sprint06/rodar_instrucoes.py --a-partir-de 2
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
LOGS_DIR = PROJECT_ROOT / "experimentos" / "logs"

# Os mesmos caminhos de comum.py, repetidos para este processo não carregar o
# torch (centenas de MB) enquanto o filho treina.
RESULTS_DIR = HERE / "resultados"
MODEL_PATH = PROJECT_ROOT / "checkpoints" / "sprint06-instrucoes-gpt2-medium.pth"
BOOK_RESPONSES = RESULTS_DIR / "respostas-livro.json"

# (script, o que faz, duração em CPU, arquivos que precisa encontrar)
STEPS = [
    ("livro_instrucoes.py", "L9-L14, o fine-tuning do livro", "~1 h 30", []),
    ("instrucao_experimentos.py", "I1-I2, antes x depois e a máscara", "~1 h 30", [MODEL_PATH, BOOK_RESPONSES]),
    ("avaliacao_instrucoes.py", "I3-I4, métricas das respostas", "segundos", [BOOK_RESPONSES]),
]

# O que os três passos geram e vai para o repositório (o checkpoint e os logs não vão).
RESULT_FILES = [
    "livro-instrucoes.md",
    "respostas-livro.json",
    "figuras/livro-instrucoes-perdas.png",
    "instrucoes.md",
    "respostas-mascara.json",
    "figuras/instrucoes-mascara-perdas.png",
    "instrucoes-avaliacao.md",
    "figuras/instrucoes-f1.png",
]

MIN_FREE_GB = 10


def available_memory_gb() -> float | None:
    """RAM disponível, sem dependência nova: /proc/meminfo no Linux,
    GlobalMemoryStatusEx no Windows. Em outro sistema, None (e nada é avisado)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for linha in meminfo.read_text().splitlines():
            if linha.startswith("MemAvailable:"):
                return int(linha.split()[1]) / 1024**2  # kB -> GB
        return None
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (nome, ctypes.c_ulonglong)
                for nome in ("total_phys", "avail_phys", "total_page", "avail_page",
                             "total_virtual", "avail_virtual", "avail_extended")
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.avail_phys / 1024**3
    return None


def keep_awake() -> None:
    """No Windows, pede ao sistema para não suspender enquanto este processo
    roda (ES_CONTINUOUS | ES_SYSTEM_REQUIRED). Vale até o processo terminar."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def run(script: str, log_path: Path) -> int:
    """Roda um script de experimentos/sprint06/ com o mesmo Python, copiando
    cada linha da saída para a tela e para o log. Devolve o código de saída."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with open(log_path, "w", encoding="utf-8") as log, subprocess.Popen(
        [sys.executable, str(HERE / script)],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as processo:
        for linha in processo.stdout:
            texto = linha.decode("utf-8", errors="replace")
            sys.stdout.write(texto)
            sys.stdout.flush()
            log.write(texto)
            log.flush()
    return processo.returncode


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a-partir-de", type=int, default=1, choices=range(1, len(STEPS) + 1), metavar="N",
                        help="começa no passo N (1, 2 ou 3), reaproveitando o que os anteriores gravaram")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    livre = available_memory_gb()
    if livre is not None and livre < MIN_FREE_GB and args.a_partir_de < len(STEPS):
        print(f"AVISO: {livre:.1f} GB de RAM disponível, e o fine-tuning pede ~{MIN_FREE_GB} GB. "
              "Feche o navegador e outros programas pesados antes de deixar rodando.\n")
    keep_awake()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    inicio = time.perf_counter()
    for numero, (script, descricao, duracao, requisitos) in enumerate(STEPS, start=1):
        if numero < args.a_partir_de:
            continue
        faltando = [relative(path) for path in requisitos if not path.exists()]
        if faltando:
            print(f"O passo {numero} precisa de {', '.join(faltando)}, que os passos anteriores gravam. "
                  "Rode sem --a-partir-de.")
            return 1

        log = LOGS_DIR / f"e5-{Path(script).stem}.log"
        print(f"\n=== Passo {numero}/{len(STEPS)}: {script} ({descricao}, {duracao}). Log: {relative(log)}\n",
              flush=True)
        comeco = time.perf_counter()
        codigo = run(script, log)
        minutos = (time.perf_counter() - comeco) / 60
        if codigo != 0:
            print(f"\n=== O passo {numero} falhou (código {codigo}) depois de {minutos:.0f} min. "
                  f"Log: {relative(log)}. Para retomar dele: --a-partir-de {numero}")
            return codigo
        print(f"\n=== Passo {numero} terminou em {minutos:.0f} min.", flush=True)

    print(f"\nTudo pronto em {(time.perf_counter() - inicio) / 60:.0f} min. Arquivos gerados para versionar:")
    for nome in RESULT_FILES:
        path = RESULTS_DIR / nome
        print(f"  {'ok ' if path.exists() else 'FALTA'} {relative(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
