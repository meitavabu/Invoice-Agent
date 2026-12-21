# בחירת מודלים ראשונית · 6 בדצמבר 2026

בחרנו ב־GroqCloud Free ובמפתח קבוצתי אחד. מודל הפיתוח הוא openai/gpt-oss-120b ומודל ההשוואה הוא openai/gpt-oss-20b. שניהם תומכים בהפעלת הכלים המקומיים של הסוכן. השוואה באותו ספק משאירה את המתאם, הסכמות והגדרות הבקשה זהים. בחירת המודל להגשה תתבסס על סט הבדיקה באפיק 4.

לפי הטבלה הציבורית שנבדקה בתאריך שלעיל, לכל אחד מהמודלים מופיעים 30 בקשות בדקה, 1,000 ביום, 8,000 טוקנים בדקה ו־200,000 ביום. לרישום סופי בדוח בודקים שוב את המכסה בפועל בחשבון הקבוצה ומצרפים תאריך. במהלך ההערכה סופרים כל ניסיון בקשת מודל, כולל שגיאות.

- [מגבלות Groq](https://console.groq.com/docs/rate-limits)
- [תמיכה בקריאה לכלים](https://console.groq.com/docs/tool-use/overview)
- [מכסות החשבון](https://console.groq.com/settings/limits)

## עבודה בקוד

המסך מקבל את אפשרויות המודל דרך App.list_models. מימוש השירות יעביר קריאה זו אל agent.models.list_models(settings). ברירת המחדל היא הפריט הראשון. לולאת הסוכן קוראת ל־complete(settings, messages, tools, model_id=turn.model_id) פעם אחת לכל ניסיון. המתאם מחזיר AssistantMessage עם content ו־tool_calls. משתמשים ב־history_entry() כדי לצרף את תשובת העוזר להיסטוריה, מאמתים את arguments מול חוזה הכלי, ואחרי הפעלתו מוסיפים הודעת tool עם אותו tool_call_id. רישום החלטה עובר דרך האישור של App.resolve. ProviderError מכיל fault תואם לחוזה.

קריאה ל־Settings() טוענת הגדרות פעם אחת בעת יצירת השירות. אפשר להחליף PRIMARY_MODEL או COMPARISON_MODEL בסביבה בעת שינוי זמינות המודלים. שני הערכים נדרשים להיות שונים. דוגמאות ובדיקות מקומיות פועלות ללא מפתח. בדיקת הספק החי מפורטת ב[הוראות ההתחלה](../../README.md). יש לרשום את תוצאת הניסיון בפועל לכל מודל ולהוסיף את מדידת האמינות המלאה באפיק 4.

## Live Provider Verification (2026-12-20)

- **Provider:** GroqCloud Free (`https://api.groq.com/openai/v1/chat/completions`)
- **Rate-limit check date:** 2026-12-06 (public GroqCloud Free limits: 30 RPM, 1,000 RPD, 8,000 TPM, 200,000 TPD per model)
- **Live verification date:** 2026-12-20
- **Prompt:** Hebrew smoke-test prompt ("בדוק את חשבונית INV-2 בעזרת הכלי match_invoice.")
- **Command:** `uv run python -m agent.check_models` (exit code `0`)

| Role | Model ID | Successes / Attempts | Observed Outcome |
|---|---|---:|---|
| Primary | `openai/gpt-oss-120b` | `1/1` | Passed — returned `match_invoice(inv_id="INV-2")` |
| Comparison | `openai/gpt-oss-20b` | `1/1` | Passed — returned `match_invoice(inv_id="INV-2")` |

### Configuration and Integration Notes

- **Secret loading:** `Settings` loads `GROQ_API_KEY` from local `.env` or hosted environment/Secrets with environment variables taking precedence over `.env`. Keys are kept outside Git. Running `uv run python -m agent.check_models` without a configured key exits with code `2`.
- **Model list wiring:** `agent.models.list_models(settings)` returns the ordered `ModelOption` list (`primary_model` first, `comparison_model` second) for `App.list_models` (wired in `agent/service.py` and consumed by `ui/app.py`).
- **Live quota check (`2026-12-21`):** Response headers on the team GroqCloud Free key report `x-ratelimit-limit-requests: 100` (100 RPD per model) and `x-ratelimit-limit-tokens: 8000` (8,000 TPM per model), rather than 1,000 RPD listed in the public table on `2026-12-06`. Live `agent.check_models` passed `1/1` on both models on `2026-12-21`.
