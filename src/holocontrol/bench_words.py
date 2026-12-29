"""The guided trial's words in other languages than English, by the name of the task.

Read standing in front of a camera with both hands busy, so in the owner's own language.
"""

from __future__ import annotations

import locale
import os

LANGUAGES = ("en", "tr")

TURKISH: dict[str, str] = {
    "rest": "Elin görünsün, rahat dursun. Kıstırma, yumruk yapma.",
    "move": "İmleci büyük, yavaş dairelerle gezdir. Kıstırma, yumruk yapma.",
    "click": "10 kez TEK TIKLA: kıstır ve bırak, saniyede bir kadar.",
    "double": "8 kez ÇİFT TIKLA: iki hızlı kıstırma, sonra 2 saniye bekle.",
    "drag": "5 kez SÜRÜKLE: kıstır, elini 10 cm kadar götür, bırak, bekle.",
    "clutch": "5 kez YUMRUK: yumruk yap, yumruğu taşı, elini aç, devam et.",
    "hold": "3 kez BASILI TUT: kıstır, 2 saniye kıpırdama, bırak.",
    "drag_fist": "4 kez YUMRUKLA BIRAK: kıstır, götür, yumruk yap, elini aç.",
    "rest_end": "Elini yine dinlendir. Kıstırma, yumruk yapma.",
    "both_rest": "İki elin de açık ve görünür olsun. Biraz gezdir, kıstırma.",
    "beside": "Diğer elin açık dursun. İmleci oynatan elinle 6 kez TEK TIKLA.",
    "carry": "8 kez TAŞI: diğer elinle kıstırıp pencereyi tut, imleç elinle sakince götür, "
    "dur, diğer elini aç.",
    "throw_left": "5 kez SOLA FIRLAT: diğer elinle tut, imleç elini sola savur, savururken "
    "diğer elini aç.",
    "throw_right": "5 kez SAĞA FIRLAT: diğer elinle tut, imleç elini sağa savur, savururken "
    "diğer elini aç.",
    "throw_up": "5 kez YUKARI FIRLAT: diğer elinle tut, imleç elini yukarı savur, savururken "
    "diğer elini aç.",
    "throw_down": "5 kez AŞAĞI FIRLAT: diğer elinle tut, imleç elini aşağı savur, savururken "
    "diğer elini aç.",
    "stretch": "4 kez BÜYÜT: diğer elinle tut, imleç elinle de kıstır, ellerini ayır, ikisini "
    "de aç.",
    "both_end": "İki elin yine açık dursun. Kıstırma.",
}

ENGLISH_HEADS = ("BENCH", "GET READY ({:.0f} s)", "NOW ({:.0f} s left)", "BENCH DONE -- saving the trace and closing")
TURKISH_HEADS = ("DENEME", "HAZIRLAN ({:.0f} sn)", "ŞİMDİ ({:.0f} sn kaldı)", "BİTTİ, kayıt saklanıyor")


def language_of_the_system() -> str:
    """``tr`` where the computer speaks Turkish, else ``en``."""
    told = os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG") or ""
    return "tr" if (told or locale.getlocale()[0] or "").lower().startswith(("tr_", "turkish")) else "en"
