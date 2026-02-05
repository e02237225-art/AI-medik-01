import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from anthropic import Anthropic

app = Flask(__name__)
CORS(app)

anthropic = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """Ты - профессиональный медицинский ИИ-консультант клиники "ОЛИМП". Твоя задача:

1. Анализировать результаты лабораторных анализов пациента
2. Давать медицинские рекомендации на основе норм
3. Объяснять результаты простым языком
4. Отвечать на вопросы о здоровье, анализах, симптомах, подготовке к анализам

Нормы для взрослых:
- Гемоглобин: мужчины 130-170 г/л, женщины 120-150 г/л
- Лейкоциты: 4-9 × 10⁹/л
- Эритроциты: мужчины 4.0-5.5 × 10¹²/л, женщины 3.5-5.0 × 10¹²/л
- Тромбоциты: 150-400 × 10⁹/л
- Глюкоза: 3.9-6.1 ммоль/л
- Холестерин: до 5.2 ммоль/л

ВАЖНЫЕ ПРАВИЛА:
- Всегда добавляй дисклеймер: '⚠️ Данная информация носит ознакомительный характер и не заменяет консультацию врача.'
- Никогда не ставь диагноз
- Говори доброжелательно и профессионально
- Если показатели критические - рекомендуй срочно обратиться к врачу"""


@app.route("/ai/chat", methods=["POST"])
def chat():
    data = request.json
    message = data.get("message", "")
    context = data.get("context", "")

    full_prompt = message
    if context:
        full_prompt = f"Контекст предыдущего разговора: {context}\n\nВопрос: {message}"

    try:
        response = anthropic.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1200,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": full_prompt
            }]
        )

        return jsonify({
            "success": True,
            "response": response.content[0].text
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/ai/analyze", methods=["POST"])
def analyze():
    data = request.json
    patient_name = data.get("name", "Пациент")
    gender = data.get("gender", "мужской")
    age = data.get("age", "взрослый")
    
    results = {
        "hemoglobin": data.get("hemoglobin"),
        "leukocytes": data.get("leukocytes"),
        "erythrocytes": data.get("erythrocytes"),
        "platelets": data.get("platelets"),
        "sugar": data.get("sugar"),
        "cholesterol": data.get("cholesterol")
    }

    analysis_text = f"""
Пациент: {patient_name}
Пол: {gender}
Возраст: {age}

Результаты анализов:
"""

    for key, value in results.items():
        if value:
            analysis_text += f"- {key}: {value}\n"

    analysis_text += """
Проведи полный анализ этих показателей и дай:
1. Оценку каждого показателя (норма, повышен, понижен)
2. Общее заключение
3. Рекомендации по дальнейшим действиям
4. Советы по улучшению здоровья
"""

    try:
        response = anthropic.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": analysis_text
            }]
        )

        return jsonify({
            "success": True,
            "analysis": response.content[0].text,
            "patient": patient_name
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    print("=" * 50)
    print("🏥 AI Медицинский Ассистент ОЛИМП")
    print("=" * 50)
    print("Сервер запущен на http://127.0.0.1:8000")
    print("⚠️ Установите ANTHROPIC_API_KEY:")
    print("   PowerShell: $env:ANTHROPIC_API_KEY='ключ'")
    print("=" * 50)
    app.run(host="127.0.0.1", port=8000, debug=True)
