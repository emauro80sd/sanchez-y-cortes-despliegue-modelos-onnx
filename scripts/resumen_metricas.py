"""Imprime en Markdown las métricas de la etapa test (para el resumen de GitHub Actions).

    python -m scripts.resumen_metricas >> "$GITHUB_STEP_SUMMARY"
"""

from __future__ import annotations

import json

from scripts.config import RUTA_METRICAS


def main() -> None:
    if not RUTA_METRICAS.exists():
        print("### Métricas del modelo\n\nNo se generaron métricas (las pruebas no llegaron a evaluar el modelo).")
        return
    m = json.loads(RUTA_METRICAS.read_text(encoding="utf-8"))
    u = m["umbrales"]
    base = m.get("linea_base")

    def marca(ok: bool) -> str:
        return "✅" if ok else "❌"

    print(f"### Métricas del modelo `{m['modelo']}`\n")
    print(f"Evaluado con **{m['n_muestras']:,}** imágenes de prueba descargadas del bucket.\n")
    print("| Métrica | Valor | Umbral | |")
    print("|---|---|---|---|")
    print(f"| Accuracy | {m['accuracy']:.4f} | ≥ {u['min_accuracy']} | {marca(m['accuracy'] >= u['min_accuracy'])} |")
    if base:
        limite = base["accuracy"] - u["max_degradacion"]
        print(
            f"| Accuracy vs. producción (`{base['modelo']}` = {base['accuracy']:.4f}) | "
            f"{m['accuracy'] - base['accuracy']:+.4f} | caída ≤ {u['max_degradacion']} | {marca(m['accuracy'] >= limite)} |"
        )
    else:
        print("| Accuracy vs. producción | — | sin modelo en producción todavía | ➖ |")
    print(
        f"| Recall mínimo por dígito (dígito {m['clase_recall_min']}) | {m['recall_min']:.4f} | "
        f"≥ {u['min_recall_clase']} | {marca(m['recall_min'] >= u['min_recall_clase'])} |"
    )
    print(f"| Latencia por imagen (p95) | {m['latencia_ms_p95']:.2f} ms | — | |")
    print(f"\nSHA-256 del modelo: `{m['sha256']}`")


if __name__ == "__main__":
    main()
