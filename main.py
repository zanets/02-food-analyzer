from google import genai
from PIL import Image
from google.genai import types
from pydantic import BaseModel
from typing import List
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ["GENMINI_API_KEY"]

client = genai.Client(api_key=api_key)

# 定義單項食材
class FoodItem(BaseModel):
    name: str
    weight_g: int
    calories: int

# 定義整體的分析報告
class NutritionReport(BaseModel):
    total_calories: int
    items: List[FoodItem]
    health_advice: str
    confidence_score: float # 0.0 ~ 1.0 的信心度

# 讀取本地圖片
img = Image.open('example.jpg')

model_id = "gemini-2.0-flash"

system_instruction = """
你是一位專業的 AI 營養師。你的任務是分析用戶上傳的食物照片並估算熱量。
請遵循以下邏輯：
1. 辨識照片中所有的食物組成（主食、肉類、蔬菜、醬料）。
2. 尋找比例尺（如餐具、手掌或盤子大小）來推估份量。
3. 考慮烹飪方式（如炸、煎、炒、蒸）對熱量的影響。
4. 嚴格以 JSON 格式回傳結果，不要包含 Markdown 的代碼塊標籤 (如 ```json ) 或任何額外文字。
"""

# 3. 定義用戶端 Prompt (User Prompt)
user_prompt = "請分析這張照片中的食物熱量。如果是外食，請保守估計（偏高估計）。"

# 5. 呼叫 Gemini API
response = client.models.generate_content(
    model=model_id,
    config=types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.1, # 調低隨機性
        response_mime_type="application/json", # 強制模型輸出標準 JSON
        response_schema=NutritionReport
    ),
    contents=[user_prompt, img]
)


print(response.text)
