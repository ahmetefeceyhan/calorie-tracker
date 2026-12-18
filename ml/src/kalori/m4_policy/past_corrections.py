"""`past_corrections` — M4 bağlamının son alanı (tanım: docs/ARAYUZLER.md, değerler: configs/m4.yaml).

    past_corrections = (k + m·p0) / (n + m)

n: kullanıcının top-1 tahmini `class_id` olan son `window` öğünü; k: bunlardan sınıfın düzeltildiği öğün sayısı.
Geçmiş yoksa p0. Dart karşılığı: app/lib/m5_agent/policy_context.dart (`pastCorrections`); simülatör bunu kullanır.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def past_corrections(meals: Iterable[Mapping], class_id: int, window: int = 20, m: float = 5, p0: float = 0.2) -> float:
    """`meals`: MealLog sözlükleri, zaman sırasıyla. `top1_class_id`'si olmayan öğün sayılmaz."""
    same = [x for x in meals if x.get("top1_class_id") == class_id]
    recent = same[-window:] if window > 0 else []
    k = sum(1 for x in recent if x.get("class_corrected"))
    return (k + m * p0) / (len(recent) + m)
