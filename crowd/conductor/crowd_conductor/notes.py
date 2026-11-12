"""The Conductor's own notes to a phone (a ticket's `note`), stored in English and shown in the gig's `public.lang`.

The phone page translates its own words (`crowd/web/src/lib/i18n.ts`); these are the ones only the Conductor knows.
Call sites use the constants, so a reworded note can't fall out of the table. A Maker's own note passes through as it
wrote it (the gig's brief sets its language).
"""

from __future__ import annotations

MAKING = "Your idea is being made."
AGENT_AWAY = "Waiting for the agent to come back. Your place is kept."
FAILED = "We couldn't make this one, sorry. Try another idea?"
TOO_EXPENSIVE = "This one got too expensive to finish, sorry."
REMOVED = "This idea was removed."
NIGHT_ENDED = "The night ended before this one was made."
IMAGE_UNREADABLE = "One of your images couldn't be read. Please send it again."
CUE_FAILED = "Your piece couldn't be loaded on the wall, sorry."

_NL = {
    MAKING: "Je idee wordt gemaakt.",
    AGENT_AWAY: "Even wachten tot WZRD terug is. Je plek blijft bewaard.",
    FAILED: "Dit lukte niet, sorry. Probeer je een ander idee?",
    TOO_EXPENSIVE: "Dit werd te groot om af te maken, sorry.",
    REMOVED: "Dit idee is weggehaald.",
    NIGHT_ENDED: "De avond was voorbij voor dit klaar was.",
    IMAGE_UNREADABLE: "Een van je foto's kon niet gelezen worden. Stuur ze opnieuw.",
    CUE_FAILED: "Je kunstwerk kon niet op de muur gezet worden, sorry.",
}


def for_phone(note: str | None, lang: str | None) -> str | None:
    return _NL.get(note, note) if lang == "nl" and note else note
