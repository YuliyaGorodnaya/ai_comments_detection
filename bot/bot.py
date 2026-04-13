import aiohttp
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import Message

API_URL = "http://127.0.0.1:8000/predict"   # FastAPI
BOT_TOKEN = "8080860110:AAHYvx8ojlnHxpr6HmLhoqCnbaDvbueM5MU"

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(Command("start"))
async def start_handler(message: Message):
    await message.answer(
        "Привет! Я бот 🤖, который поможет определить, сгенерирован ли русскоязычный комментарий/отзыв ИИ.\n\n"
        "Я использую три модели одновременно, и они могут давать разные ответы, потому что обращают внимание на различные места и комбинации в тексте.\n\n"
        "Модели расположены по возрастанию точности.\n\n"
        "Я ещё учусь и могу ошибаться 🥹\n\n"
        "Просто отправь мне текст комментария/отзыва целиком 💬, и я постараюсь помочь!"
    )

from aiogram import F

@dp.message(F.animation | F.photo | F.video | F.sticker | F.voice | F.audio)
async def unsupported_handler(message: Message):
    await message.answer(
        "Я могу анализировать только текстовые сообщения.\n"
        "Пожалуйста, отправь комментарий в виде текста ✍️"
    )

@dp.message()
async def predict_handler(message: Message):
    text = message.text

    async with aiohttp.ClientSession() as session:
        async with session.post(API_URL, json={"text": text}) as resp:
            if resp.status != 200:
                await message.answer("Ошибка сервера. Попробуй позже.")
                return

            data = await resp.json()

    # Формируем красивый ответ
    result_lines = []

    for i, model in enumerate(data["models"], start=1):
        name = model["name"]
        label = model["label"]
        prob = round(model["prob"] * 100, 2)

        # Определяем текст и эмодзи
        if label == "human":
            verdict = "считает, что этот текст написан человеком 👩‍💻✍️"
        else:
            verdict = "считает, что этот текст сгенерирован ИИ 🅰️ℹ️"

        # Формируем строку
        line = (
            f"{i}️⃣ *{name}* {verdict}\n"
            f"    ({prob} % уверенности)\n"
        )

        result_lines.append(line)

    final_text = "\n".join(result_lines)

    await message.answer(final_text, parse_mode="Markdown")


def main():
    dp.run_polling(bot)


if __name__ == "__main__":
    main()
