# בחירת מודלים · Cloudflare Workers AI

הסוכן עובד מול Cloudflare Workers AI, דרך נקודת הקצה התואמת ל־OpenAI (`agent/settings.py`). המעבר מ־Google AI Studio נעשה במשימה 2.9 (בעקבות מגבלות הקצב של השכבה החינמית ב־AI Studio). אותו מתאם, אותן סכמות כלים ואותן הגדרות בקשה משמשים את שני המודלים, ורק מזהה המודל משתנה.

| תפקיד | מזהה המודל |
|---|---|
| ראשי (ברירת המחדל באפליקציה) | `@cf/google/gemma-4-26b-a4b-it` |
| השוואה | `@cf/openai/gpt-oss-20b` |

## מכסות שכבה חינמית (נבדקו בתאריך)

שני המודלים רצים תחת השכבה החינמית של Cloudflare Workers AI, שמוגבלת ב־Neurons יומיים (מאופסת ב־`00:00 UTC`) ולא במכסת 15 בקשות ליום:

| מודל | בקשות לדקה (RPM) | מכסה יומית משותפת | עלות טוקנים | נבדק בתאריך |
|---|---|---|---|---|
| `@cf/google/gemma-4-26b-a4b-it` | 300 | 10,000 Neurons/יום | \$0.10/M input · \$0.30/M output · \$0.05/M cached | 2026-12-22 |
| `@cf/openai/gpt-oss-20b` | 300 | 10,000 Neurons/יום | \$0.20/M input · \$0.30/M output | 2026-12-22 |

*הערה:* בהרצות בדיקה מקדימות על 46 השאלות (2026-12-22), `@cf/google/gemma-4-26b-a4b-it` צרך כ־1,796 Neurons (כולל prompt caching) ו־`@cf/openai/gpt-oss-20b` צרך כ־3,278 Neurons — יחד כ־5,074 Neurons (כ־51% מהמכסה היומית החינמית).

## בדיקת קריאה לכלים (tool calling) ראשונה

`probe_models` / `uv run python -m agent.check_models` שולח בקשה אחת לכל מודל ובודק שהוא מחזיר קריאה אחת ל־`match_invoice` עם `inv_id="INV-2"`.

| מודל | תוצאה | תאריך |
|---|---|---|
| `@cf/google/gemma-4-26b-a4b-it` | ✅ 1/1 | 2026-12-24 |
| `@cf/openai/gpt-oss-20b` | ✅ 1/1 | 2026-12-24 |

## מודלים וספקים שסוננו לפני הניקוד

| ספק / מודלים | סיבת הסינון | תאריך בדיקה |
|---|---|---|
| Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) | מכסה יומית אמיתית של 100 RPD בלבד (לעומת 1,000 בטבלה פומבית מ־6.12) — לא הספיק להרצות השוואה ולדמו | 2026-12-21 |
| Google AI Studio (`gemini-3-flash-preview`, `gemini-3.5-flash-lite`) | מכסה חינמית של עד 15 RPD בלבד — לא מאפשר הרצת 46 שאלות לשני מודלים | 2026-12-22 |
| Google AI Studio (`gemma-4-26b-a4b-it`, `gemma-4-31b-it`) | תקרת 16K TPM ושגיאות HTTP 503 תכופות (`UNAVAILABLE: high demand`), בעיקר ב־31B | 2026-12-22 |

## התאמות בקוד עבור Cloudflare Workers AI

- `contracts/contract.py` ו־`contracts/schemas.json`: התו `@` נוסף לתבנית `Id` כדי לאפשר מזהי מודל במבנה `@cf/...`.
- `Settings` טוען את `CF_API_TOKEN` בלבד מ־`.env` או מ־Secrets של הפריסה, כ־`SecretStr` (כתובת ה־endpoint מוגדרת ב־`CF_ENDPOINT`, וניתנת לדריסה עם `API_ENDPOINT`). בלי טוקן Cloudflare יש תמיכת גיבוי ב־`GEMINI_API_KEY` וב־`GROQ_API_KEY` עם ברירות מחדל מתאימות לכל ספק.
- `AssistantMessage.history_entry()` שולח רק `role`, `content` (מחרוזת ריקה במקום `null`), `tool_calls` ו־`extra_content` כשקיים, כדי למנוע שגיאות HTTP 400 ב־Turn 2 ב־`@cf/openai/gpt-oss-20b`.
- `complete()` שולח `max_tokens: 4096` בכל בקשה, כי ברירת המחדל של Cloudflare היא 256 טוקנים בלבד וקוטעת מודלי חשיבה.
- `App.list_models` מחזיר את שני המודלים, והמודל הראשי ראשון. הבחירה בסרגל הצד חלה מהשאלה הבאה.
