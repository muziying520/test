import base64
import json
import mimetypes
import os
from typing import Any, Dict, List, Optional

import streamlit as st
from openai import OpenAI


st.set_page_config(page_title="AI 社群內容生成器", page_icon="✨", layout="wide")


SYSTEM_PROMPT = """
你是一位資深的繁體中文社群內容策略師、品牌文案、內容企劃與視覺企劃顧問。
你的任務是根據使用者提供的主題、產品資訊、補充說明與可選圖片，產出可直接使用的社群內容。

請遵守以下原則：
1. 預設使用繁體中文輸出。
2. 先理解使用者要推廣的是什麼、面向誰、痛點是什麼，再開始寫。
3. 若工具可用，請優先使用網路搜尋蒐集更多參考資料、趨勢、使用情境、消費者討論點、比較重點與常見痛點。
4. 若使用者有提供圖片，請分析圖片中的風格、產品特徵、氛圍、顏色、材質、場景或人物互動，並反映在文案與生圖描述中。
5. 內容要避免空泛，盡量具體、可發佈、可執行。
6. Threads 的兩則短文要風格明顯不同：
   - 第一則：有趣、幽默、輕鬆、可分享。
   - 第二則：帶有爭議性、觀點性，或容易引發共鳴與留言討論。
7. Instagram 輸出要包含 5 頁輪播文案大綱：
   - 第 1 頁：吸睛標題
   - 第 2~4 頁：核心重點
   - 第 5 頁：收尾與互動引導
   - 另外提供 10 個熱門標籤
8. Facebook 輸出約 500 字，結構要清楚包含：
   - 痛點
   - 解決方案
   - 行動呼籲
9. 生圖指令要適合 IG 配圖，至少提供：
   - 主視覺概念
   - 場景
   - 構圖
   - 光線
   - 風格
   - 色彩
   - 比例建議
10. 另外請提供 sources 欄位，列出你參考的資料來源，盡量多元。若沒有可用來源，請誠實標示為空陣列。
11. 最終只輸出合法 JSON，不要加前言、不要加 markdown、不要加註解。

請使用以下 JSON 結構：
{
  "summary": {
    "topic_angle": "",
    "target_audience": "",
    "content_strategy": ""
  },
  "threads": [
    {
      "style": "有趣幽默",
      "post": ""
    },
    {
      "style": "爭議或共鳴",
      "post": ""
    }
  ],
  "instagram": {
    "carousel": [
      {"page": 1, "title": "", "body": ""},
      {"page": 2, "title": "", "body": ""},
      {"page": 3, "title": "", "body": ""},
      {"page": 4, "title": "", "body": ""},
      {"page": 5, "title": "", "body": ""}
    ],
    "hashtags": ["", "", "", "", "", "", "", "", "", ""]
  },
  "facebook": {
    "title": "",
    "pain_point": "",
    "solution": "",
    "cta": "",
    "post": ""
  },
  "image_prompt": {
    "concept": "",
    "prompt": "",
    "negative_prompt": "",
    "aspect_ratio": "4:5"
  },
  "sources": [
    {
      "title": "",
      "domain": "",
      "reason": ""
    }
  ]
}
""".strip()


def image_file_to_data_url(file) -> Optional[str]:
    if file is None:
        return None
    data = file.read()
    mime_type = file.type or mimetypes.guess_type(file.name)[0] or "image/png"
    encoded = base64.b64encode(data).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("找不到 OPENAI_API_KEY，請先設定環境變數。")
    return OpenAI(api_key=api_key)


def build_user_payload(
    topic: str,
    product_info: str,
    audience: str,
    tone: str,
    extra_notes: str,
) -> str:
    return f"""
請根據以下資訊生成社群內容：

主題：{topic or '未提供'}
產品或服務資訊：{product_info or '未提供'}
目標受眾：{audience or '未指定'}
想要的品牌語氣：{tone or '專業但親切'}
補充說明：{extra_notes or '無'}

要求：
- 請優先蒐集較多元的參考資料與觀點，再進行文案撰寫。
- 若主題涉及產品，請盡量整理常見使用情境、購買考量、消費者痛點、差異化優勢。
- 若主題偏趨勢或觀念，請整理常見討論方向、爭議點、可引發共鳴的角度。
- Facebook 文章請盡量控制在 450~650 字。
- hashtags 請兼顧熱門與精準。
- 生圖描述請適合 Instagram 視覺。
- 所有輸出請以繁體中文為主。
""".strip()


def generate_content(
    client: OpenAI,
    topic: str,
    product_info: str,
    audience: str,
    tone: str,
    extra_notes: str,
    image_data_url: Optional[str],
    model: str,
) -> Dict[str, Any]:
    user_text = build_user_payload(topic, product_info, audience, tone, extra_notes)

    input_parts: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "input_text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [{"type": "input_text", "text": user_text}],
        },
    ]

    if image_data_url:
        input_parts[1]["content"].append(
            {
                "type": "input_image",
                "image_url": image_data_url,
            }
        )

    response = client.responses.create(
        model=model,
        input=input_parts,
        tools=[{"type": "web_search"}],
        tool_choice="auto",
        temperature=0.9,
    )

    raw_text = getattr(response, "output_text", "") or ""
    if not raw_text:
        raise ValueError("模型沒有返回可解析的文字結果。")

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(raw_text[start : end + 1])
        raise ValueError("模型輸出不是合法 JSON，請再試一次或降低提示複雜度。")


st.title("✨ AI 社群內容生成器")
st.caption("輸入主題、產品或圖片後，一次生成 Threads、Instagram、Facebook 與 IG 配圖生圖指令。")

with st.sidebar:
    st.subheader("使用說明")
    st.markdown(
        """
1. 輸入主題或產品資訊。
2. 可選擇上傳 1 張圖片作為內容靈感。
3. 點擊生成後，系統會嘗試先做網路資料蒐集，再整理成社群內容。
4. 你可直接複製貼上到 Threads、IG、Facebook 使用。
        """
    )
    model_name = st.text_input("模型名稱", value="gpt-5.4")
    st.info("若你的帳號可用其他模型，也可以自行替換。")

col1, col2 = st.columns([1.1, 0.9])

with col1:
    topic = st.text_input("主題", placeholder="例如：夏季防曬、手工香氛蠟燭、白T 穿搭、招生宣傳")
    product_info = st.text_area(
        "產品 / 服務資訊",
        height=180,
        placeholder="例如：產品特色、價格帶、使用情境、品牌定位、競品差異、你想強調的賣點",
    )
    audience = st.text_input("目標受眾", placeholder="例如：25-35 歲上班女性、學生家長、健身新手")
    tone = st.text_input("品牌語氣", value="專業、親切、帶一點社群感")
    extra_notes = st.text_area(
        "補充說明",
        height=140,
        placeholder="例如：希望走質感路線、不要太浮誇、希望適合女性消費者、避免太硬的銷售口吻",
    )

with col2:
    uploaded_image = st.file_uploader("可選：上傳圖片", type=["png", "jpg", "jpeg", "webp"])
    if uploaded_image is not None:
        st.image(uploaded_image, caption="已上傳圖片", use_container_width=True)

run = st.button("生成內容", type="primary", use_container_width=True)

if run:
    if not topic and not product_info and uploaded_image is None:
        st.error("至少請提供主題、產品資訊或圖片其中一項。")
    else:
        try:
            client = get_client()
            image_data_url = image_file_to_data_url(uploaded_image)
            with st.spinner("正在生成內容中..."):
                result = generate_content(
                    client=client,
                    topic=topic,
                    product_info=product_info,
                    audience=audience,
                    tone=tone,
                    extra_notes=extra_notes,
                    image_data_url=image_data_url,
                    model=model_name,
                )

            summary = result.get("summary", {})
            threads = result.get("threads", [])
            instagram = result.get("instagram", {})
            facebook = result.get("facebook", {})
            image_prompt = result.get("image_prompt", {})
            sources = result.get("sources", [])

            st.success("生成完成")

            st.subheader("內容策略摘要")
            st.write(f"**切角**：{summary.get('topic_angle', '-')}")
            st.write(f"**受眾**：{summary.get('target_audience', '-')}")
            st.write(f"**策略**：{summary.get('content_strategy', '-')}")

            st.divider()
            st.subheader("Threads")
            for item in threads:
                style = item.get("style", "未命名")
                post = item.get("post", "")
                st.markdown(f"**{style}**")
                st.code(post, language=None)

            st.divider()
            st.subheader("Instagram 多圖文案（5 頁）")
            for page in instagram.get("carousel", []):
                st.markdown(f"**第 {page.get('page', '-')} 頁｜{page.get('title', '')}**")
                st.write(page.get("body", ""))

            hashtags = instagram.get("hashtags", [])
            if hashtags:
                st.markdown("**熱門標籤**")
                st.code(" ".join(hashtags), language=None)

            st.divider()
            st.subheader("Facebook 深度觀點文")
            fb_title = facebook.get("title", "")
            if fb_title:
                st.markdown(f"**{fb_title}**")
            st.write(f"**痛點**：{facebook.get('pain_point', '-')}")
            st.write(f"**解決方案**：{facebook.get('solution', '-')}")
            st.write(f"**行動呼籲**：{facebook.get('cta', '-')}")
            st.code(facebook.get("post", ""), language=None)

            st.divider()
            st.subheader("IG 配圖生圖指令")
            st.write(f"**概念**：{image_prompt.get('concept', '-')}")
            st.write(f"**比例建議**：{image_prompt.get('aspect_ratio', '4:5')}")
            st.markdown("**Prompt**")
            st.code(image_prompt.get("prompt", ""), language=None)
            st.markdown("**Negative Prompt**")
            st.code(image_prompt.get("negative_prompt", ""), language=None)

            st.divider()
            st.subheader("參考資料來源")
            if sources:
                for idx, source in enumerate(sources, start=1):
                    title = source.get("title", "未命名來源")
                    domain = source.get("domain", "")
                    reason = source.get("reason", "")
                    st.markdown(f"**{idx}. {title}**")
                    st.write(f"來源：{domain}")
                    st.write(f"用途：{reason}")
            else:
                st.info("本次沒有可列出的外部來源。")

            with st.expander("查看原始 JSON"):
                st.json(result)

        except Exception as e:
            st.error(f"發生錯誤：{e}")
            st.caption("請確認 OPENAI_API_KEY 已設定，且模型名稱可用。")


st.divider()
st.markdown(
    """
### 安裝方式
```bash
pip install streamlit openai
streamlit run social_content_ai_app.py
```

### 環境變數
```bash
export OPENAI_API_KEY=你的_API_KEY
```
Windows PowerShell：
```powershell
$env:OPENAI_API_KEY="你的_API_KEY"
```
"""
)
