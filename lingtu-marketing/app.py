"""
灵图营销助手 (LingTu Marketing Assistant)
一个基于多Agent协作的爆款图文与视觉提示词生成工具。
使用 Streamlit + OpenAI 兼容 API (DeepSeek)。

运行方式：
  pip install streamlit openai
  streamlit run app.py
"""

import streamlit as st
import json
import re
import time
from typing import Optional, Any
from openai import OpenAI, APIError, AuthenticationError, RateLimitError

# =============================================================================
# 页面配置
# =============================================================================
st.set_page_config(
    page_title="灵图营销助手",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# 自定义样式
# =============================================================================
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;600;700&display=swap');

    .main-title {
        font-family: 'Noto Sans SC', sans-serif;
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
        letter-spacing: 2px;
    }

    .sub-title {
        font-size: 1rem;
        color: #888;
        margin-bottom: 1.5rem;
    }

    .section-card {
        background: #f8f9fa;
        border-radius: 14px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.5rem;
        border-left: 5px solid #667eea;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    .copy-text {
        background: #ffffff;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        font-size: 0.95rem;
        line-height: 1.7;
        color: #333;
        border: 1px solid #eee;
    }

    .prompt-box {
        background: #1a1a2e;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: #e8e8e8;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.85rem;
        line-height: 1.55;
        border: 1px solid #2a2a3e;
    }

    .tag-badge {
        display: inline-block;
        background: #eef0ff;
        color: #667eea;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
        font-weight: 500;
    }

    .divider-custom {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        margin: 2rem 0;
    }

    .section-label {
        font-weight: 600;
        font-size: 0.85rem;
        color: #667eea;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }

    .footer-text {
        text-align: center;
        color: #aaa;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #eee;
    }
</style>
""",
    unsafe_allow_html=True,
)

# =============================================================================
# 会话状态初始化
# =============================================================================
if "workflow_done" not in st.session_state:
    st.session_state.workflow_done = False
if "planner_result" not in st.session_state:
    st.session_state.planner_result = None
if "visual_result" not in st.session_state:
    st.session_state.visual_result = None
if "review_history" not in st.session_state:
    st.session_state.review_history = []
if "processing" not in st.session_state:
    st.session_state.processing = False
if "retry_count" not in st.session_state:
    st.session_state.retry_count = 0

# =============================================================================
# 侧边栏
# =============================================================================
with st.sidebar:
    st.markdown("### ⚙️ 配置面板")
    st.markdown("---")

    api_key = st.text_input(
        "API Key",
        type="password",
        placeholder="sk-...",
        help="输入你的 DeepSeek API Key（或其他兼容 OpenAI 格式的 Key）",
    )

    api_base = st.text_input(
        "API Base URL",
        value="https://api.deepseek.com/v1",
        help="默认使用 DeepSeek API，可替换为其他 OpenAI 兼容接口",
    )

    model = st.selectbox(
        "模型",
        options=["deepseek-chat", "deepseek-reasoner"],
        index=0,
        help="deepseek-chat 为通用模型，deepseek-reasoner 为推理模型",
    )

    st.markdown("---")
    st.markdown("### 💡 使用说明")
    st.markdown(
        """
1. 填入 API Key
2. 输入商品名或话题
3. 点击「一键生成」
4. 观察多 Agent 协作过程
5. 查看最终成果
        """
    )
    st.markdown("---")
    st.caption("Powered by DeepSeek + Streamlit")

# =============================================================================
# 主标题
# =============================================================================
st.markdown('<div class="main-title">✨ 灵图营销助手</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">多 Agent 智能协作 · 一键生成爆款图文与视觉提示词</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

# =============================================================================
# 工具函数
# =============================================================================

def safe_json_parse(text: str) -> Optional[dict[str, Any]]:
    """鲁棒地从 LLM 响应中提取 JSON。"""
    if not text:
        return None
    text = text.strip()

    # 1) 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2) 从 markdown 代码块中提取
    block_match = re.search(
        r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text
    )
    if block_match:
        try:
            return json.loads(block_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3) 提取最外层 {...}
    brace_match = re.search(r"\{[\s\S]*\}", text)
    if brace_match:
        candidate = brace_match.group()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return None


def call_llm(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
    model: str,
    log_func,
) -> Optional[str]:
    """调用 LLM，统一处理错误和日志。"""
    try:
        log_func("📤 发送请求...")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=4096,
            timeout=120,
        )
        content = response.choices[0].message.content
        preview = (content[:180] + "...") if len(content) > 180 else content
        log_func(f"📥 收到响应 ({len(content)} 字符)")
        log_func(f"```\n{preview}\n```")
        return content

    except AuthenticationError:
        st.error("❌ API Key 认证失败，请检查你的 Key 是否正确")
        return None
    except RateLimitError:
        st.error("⏳ API 请求频率过高，请稍后重试")
        return None
    except APIError as e:
        st.error(f"❌ API 错误: {e}")
        return None
    except Exception as e:
        st.error(f"❌ 请求异常: {e}")
        return None

# =============================================================================
# Agent 系统提示词
# =============================================================================

PLANNER_SYSTEM_PROMPT = """你是一个顶尖的社交媒体文案策划专家，专门为小红书、朋友圈等中文社交平台创作爆款内容。

你的任务：根据用户提供的话题（商品名或主题），创作 3 个小节的图文短文案。

## 文案结构要求
- **第 1 节（痛点/吸引）**：用问题或场景切入，引发读者共鸣与好奇心
- **第 2 节（产品/方案）**：自然引出产品，突出核心卖点与真实使用体验
- **第 3 节（升华/行动）**：情感升华，给出购买理由或互动引导

## 每个小节必须包含
1. **标题**：≤ 15 字，吸引眼球，可使用 emoji
2. **正文**：80-120 字，口语化、真实感强，避免硬广语气
3. **标签**：3-5 个话题标签

## 整体要求
- 语气像朋友推荐，不要像官方广告
- 适当使用感叹句、反问句增加互动感
- 可以用 emoji 点缀，但不要过度

## 输出格式（严格 JSON）
{
  "sections": [
    {
      "title": "标题1",
      "content": "正文内容...",
      "tags": ["标签1", "标签2", "标签3"]
    },
    {
      "title": "标题2",
      "content": "正文内容...",
      "tags": ["标签1", "标签2"]
    },
    {
      "title": "标题3",
      "content": "正文内容...",
      "tags": ["标签1", "标签2", "标签3", "标签4"]
    }
  ]
}

请只返回 JSON，不要包含其他说明文字。"""

VISUAL_SYSTEM_PROMPT = """You are a world-class AI image prompt engineer with deep expertise in photography, cinematography, and digital art. Your prompts are used by professionals with Midjourney, Stable Diffusion, and DALL-E.

## TASK
Based on the provided marketing copy sections, generate 3 professional English image prompts — one for each copy section.

## EACH PROMPT MUST INCLUDE
- **Subject**: Precise description of the main subject and its state/action
- **Environment**: Detailed setting, background, and surrounding elements
- **Lighting**: Specific lighting setup (golden hour, cinematic chiaroscuro, soft studio lighting, rim light, etc.)
- **Composition**: Camera angle, framing, depth of field, focal point
- **Color**: Dominant colors, color temperature, contrast
- **Mood**: Atmosphere and emotional tone
- **Camera**: Camera model, lens, aperture, film stock or art style reference (e.g., "shot on Hasselblad X1D II 50C, 90mm XCD lens, f/2.8")
- **Quality**: Resolution descriptors (8K, highly detailed, photorealistic, volumetric)

## RULES
- ALWAYS output in **English only**
- Each prompt: 40-80 words, one continuous paragraph
- Match the emotional tone of the corresponding copy section
- For product shots: emphasize textures, materials, lighting that highlights features
- For lifestyle shots: emphasize genuine emotions, natural poses, relatable scenarios

## OUTPUT FORMAT (strict JSON only)
{
  "prompts": [
    {
      "section_index": 0,
      "prompt": "Full prompt text here, approximately 40-80 words, one continuous paragraph...",
      "style_keywords": ["keyword1", "keyword2", "keyword3"]
    },
    {
      "section_index": 1,
      "prompt": "...",
      "style_keywords": ["..."]
    },
    {
      "section_index": 2,
      "prompt": "...",
      "style_keywords": ["..."]
    }
  ]
}

Return ONLY valid JSON, no extra text."""

REVIEWER_SYSTEM_PROMPT = """你是一个严格的内容审核与一致性检查专家。你的任务是验证 AI 生成的图像提示词是否与原始文案完美匹配。

## 检查维度
1. **内容一致性**：图像描述的元素是否准确反映文案中的产品、场景和使用方式？
2. **情感基调**：提示词营造的氛围（温馨/奢华/极简/活力）是否与文案情感一致？
3. **节奏对应**：第 N 组提示词是否对应第 N 节文案？
4. **品牌调性**：图像风格是否符合产品的市场定位？

## 判定标准
- **PASS**：所有检查维度都高度匹配
- **NEED_REVISION**：存在不匹配，需明确指出

## 输出格式
如果完全匹配，只输出（不要加任何其他字符）：
PASS

如果需要修改，输出严格 JSON：
{
  "status": "NEED_REVISION",
  "issues": [
    {
      "section_index": 0,
      "issue": "问题描述",
      "suggestion": "具体修改方向"
    }
  ]
}"""

# =============================================================================
# Agent 函数
# =============================================================================

def planner_agent(
    client: OpenAI, topic: str, model: str, log_func
) -> Optional[dict]:
    """Step 1: 文案策划 Agent。"""
    log_func("📝 **文案策划 Agent 启动**")
    log_func(f"📌 话题：**{topic}**")
    time.sleep(0.3)

    response = call_llm(client, PLANNER_SYSTEM_PROMPT, f"话题：{topic}", model, log_func)
    if not response:
        return None

    result = safe_json_parse(response)
    if not result or "sections" not in result:
        log_func("⚠️ JSON 解析失败，尝试将原始输出作为文案内容")
        result = {
            "sections": [
                {
                    "title": "生成内容",
                    "content": response[:300],
                    "tags": ["AI生成"],
                }
            ]
        }

    section_count = len(result.get("sections", []))
    log_func(f"✅ **文案策划完成** — {section_count} 个小节")
    return result


def visual_agent(
    client: OpenAI,
    planner_result: dict,
    model: str,
    log_func,
    feedback: Optional[dict] = None,
) -> Optional[dict]:
    """Step 2: 视觉提示词 Agent。"""
    log_func("🎨 **视觉提示词 Agent 启动**")
    copy_text = json.dumps(planner_result, ensure_ascii=False, indent=2)

    if feedback:
        log_func("🔄 **根据审核反馈重新生成**")
        issues = feedback.get("issues", [])
        for iss in issues:
            log_func(
                f"  ⚠️ 第 {iss.get('section_index', '?')} 节：{iss.get('issue', '')}"
            )
        user_prompt = (
            f"以下是文案内容及审核修改建议，请按照建议重新生成提示词。\n\n"
            f"## 文案\n{copy_text}\n\n"
            f"## 审核修改建议\n{json.dumps(feedback, ensure_ascii=False, indent=2)}"
        )
    else:
        user_prompt = f"## 文案\n{copy_text}"

    response = call_llm(client, VISUAL_SYSTEM_PROMPT, user_prompt, model, log_func)
    if not response:
        return None

    result = safe_json_parse(response)
    if not result or "prompts" not in result:
        log_func("⚠️ 视觉提示词解析失败，使用占位内容")
        return None

    count = len(result.get("prompts", []))
    log_func(f"✅ **视觉提示词生成完成** — {count} 组")
    return result


def reviewer_agent(
    client: OpenAI,
    planner_result: dict,
    visual_result: dict,
    model: str,
    log_func,
) -> Any:
    """Step 3: 风控审核 Agent。返回 "PASS" 或 包含修改建议的 dict。"""
    log_func("🔍 **风控审核 Agent 启动**")
    log_func("正在检查文案与视觉提示词的一致性...")
    time.sleep(0.3)

    review_input = json.dumps(
        {"copy": planner_result, "visual_prompts": visual_result},
        ensure_ascii=False,
        indent=2,
    )

    response = call_llm(client, REVIEWER_SYSTEM_PROMPT, review_input, model, log_func)
    if not response:
        log_func("⚠️ 审核服务异常，默认通过")
        return "PASS"

    cleaned = response.strip()
    # 检查是否为 PASS
    if cleaned.upper() == "PASS" or cleaned.upper().startswith("PASS"):
        log_func("✅ **审核通过！** 文案与视觉提示词完全匹配")
        return "PASS"

    # 尝试解析 JSON 反馈
    parsed = safe_json_parse(cleaned)
    if parsed and isinstance(parsed, dict) and "issues" in parsed:
        log_func(f"⚠️ **审核未通过** — {len(parsed['issues'])} 个问题")
        for iss in parsed["issues"]:
            log_func(
                f"  • 第 {iss.get('section_index', '?')} 节：{iss.get('issue', '')}"
            )
        return parsed

    # 非 JSON 文本反馈
    log_func(f"⚠️ **审核未通过** — 需要修改")
    return {
        "status": "NEED_REVISION",
        "issues": [
            {
                "section_index": -1,
                "issue": cleaned[:300],
                "suggestion": "请根据以上审核意见调整视觉提示词",
            }
        ],
    }

# =============================================================================
# 显示函数
# =============================================================================

def display_final_result(
    planner_result: dict,
    visual_result: Optional[dict],
    review_history: list,
):
    """以美观的 Markdown 展示最终成果。"""
    st.markdown('<hr class="divider-custom">', unsafe_allow_html=True)
    st.markdown("## 📄 最终成果展示")

    sections = planner_result.get("sections", [])
    prompts = visual_result.get("prompts", []) if visual_result else []

    max_count = max(len(sections), len(prompts))

    for i in range(max_count):
        section = sections[i] if i < len(sections) else None
        prompt_data = prompts[i] if i < len(prompts) else None

        st.markdown(f'<div class="section-card">', unsafe_allow_html=True)

        # 小节标题
        sec_title = section.get("title", "") if section else ""
        st.markdown(
            f"### 📍 第 {i+1} 节 {sec_title}",
        )

        col1, col2 = st.columns(2, gap="medium")

        # --- 左栏：文案 ---
        with col1:
            st.markdown(
                '<div class="section-label">📝 文案内容</div>',
                unsafe_allow_html=True,
            )
            if section:
                st.markdown(
                    f'<div class="copy-text">{section.get("content", "")}</div>',
                    unsafe_allow_html=True,
                )
                # 标签
                tags = section.get("tags", [])
                if tags:
                    tags_html = "".join(
                        f'<span class="tag-badge">#{t}</span>' for t in tags
                    )
                    st.markdown(
                        f'<div style="margin-top:10px;"><strong>🏷️ 标签：</strong>{tags_html}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("（未生成文案）")

        # --- 右栏：视觉提示词 ---
        with col2:
            st.markdown(
                '<div class="section-label">🎨 视觉提示词</div>',
                unsafe_allow_html=True,
            )
            if prompt_data:
                prompt_text = prompt_data.get("prompt", "")
                st.markdown(
                    f'<div class="prompt-box">{prompt_text}</div>',
                    unsafe_allow_html=True,
                )
                keywords = prompt_data.get("style_keywords", [])
                if keywords:
                    st.markdown(
                        f'<div style="margin-top:10px;"><strong>🔑 关键词：</strong>{", ".join(keywords)}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("（未生成视觉提示词）")

        st.markdown("</div>", unsafe_allow_html=True)

    # --- 审核历史 ---
    if review_history:
        with st.expander("📋 审核历史记录"):
            for idx, entry in enumerate(review_history):
                st.markdown(f"**第 {idx+1} 次审核反馈**")
                if isinstance(entry, dict):
                    st.json(entry)
                else:
                    st.write(entry)


# =============================================================================
# 主流程
# =============================================================================

def run_workflow(topic: str, api_key: str, api_base: str, model: str):
    """多 Agent 主流程：Planner → Visual → (Reviewer → Visual)ⁿ → 输出。"""
    client = OpenAI(api_key=api_key, base_url=api_base)
    review_history: list = []
    max_retries = 2
    retry_count = 0
    final_visual = None
    final_planner = None

    # --- 主状态容器 ---
    with st.status("🚀 **多 Agent 协作启动中...**", expanded=True) as status:

        def log(msg):
            status.write(msg)

        # ========== Step 1: Planner ==========
        status.update(label="📝 **Step 1/3：文案策划中...**", state="running")
        final_planner = planner_agent(client, topic, model, log)
        if not final_planner:
            status.update(label="❌ 文案策划失败", state="error")
            return
        time.sleep(0.3)

        # ========== Step 2: Visual ==========
        status.update(label="🎨 **Step 2/3：视觉提示词生成中...**", state="running")
        final_visual = visual_agent(client, final_planner, model, log)
        if not final_visual:
            status.update(label="❌ 视觉提示词生成失败", state="error")
            return
        time.sleep(0.3)

        # ========== Step 3: Reviewer + 闭环 ==========
        while retry_count <= max_retries:
            label_text = "🔍 **Step 3/3：风控审核中...**"
            if retry_count > 0:
                label_text = f"🔄 **Step 3/3：复审中（第 {retry_count}/{max_retries} 轮）...**"
            status.update(label=label_text, state="running")

            review_result = reviewer_agent(
                client, final_planner, final_visual, model, log
            )

            if review_result == "PASS":
                status.update(
                    label="✅ **全流程完成！审核通过** ✅", state="complete"
                )
                break
            else:
                review_history.append(review_result)
                if retry_count < max_retries:
                    retry_count += 1
                    # 在 status 外部显示醒目警告
                    # （status 外部的 st.warning 会在上方独立展示）
                    st.warning(
                        f"⚠️ 第 {retry_count} 次审核未通过，正在根据反馈修正视觉提示词..."
                    )
                    log(f"🔄 **第 {retry_count}/{max_retries} 次修正**")

                    final_visual = visual_agent(
                        client, final_planner, model, log, feedback=review_result
                    )
                    if not final_visual:
                        status.update(label="❌ 修正失败", state="error")
                        return
                else:
                    status.update(
                        label="⚠️ **已达最大重试次数，展示当前结果**",
                        state="error",
                    )
                    st.error(
                        "❌ 经过多次修正审核仍未通过，建议调整话题或检查 API 效果"
                    )
                    break

    # --- 保存到 session state（供跨 rerun 展示） ---
    st.session_state.planner_result = final_planner
    st.session_state.visual_result = final_visual
    st.session_state.review_history = review_history
    st.session_state.retry_count = retry_count
    st.session_state.workflow_done = True

# =============================================================================
# 用户输入与主执行
# =============================================================================

topic = st.text_input(
    "💬 **输入商品名称或话题**",
    placeholder="例如：桌面级复古咖啡机、小众香薰蜡烛、智能运动水壶...",
    help="输入你想推广的商品名称或内容主题",
    disabled=st.session_state.processing,
)

col1, col2, col3 = st.columns([1.2, 1, 4])
with col1:
    generate = st.button(
        "🚀 一键生成",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.processing,
    )
with col2:
    clear = st.button("🗑️ 清空结果", use_container_width=True)

# --- 清空操作 ---
if clear:
    st.session_state.workflow_done = False
    st.session_state.planner_result = None
    st.session_state.visual_result = None
    st.session_state.review_history = []
    st.rerun()

# --- 生成操作 ---
if generate:
    if not api_key:
        st.error("⚠️ 请在左侧侧边栏输入 API Key")
    elif not topic or not topic.strip():
        st.error("⚠️ 请输入商品名称或话题")
    else:
        st.session_state.processing = True
        try:
            run_workflow(topic.strip(), api_key, api_base, model)
        finally:
            st.session_state.processing = False

# --- 展示生成结果（当前 run 或跨 rerun） ---
if st.session_state.workflow_done and not st.session_state.processing:
    p = st.session_state.planner_result
    v = st.session_state.visual_result
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        n = len(p.get("sections", [])) if p else 0
        st.metric("📝 文案小节", n)
    with col_b:
        n = len(v.get("prompts", [])) if v else 0
        st.metric("🎨 视觉提示词", n)
    with col_c:
        st.metric("🔍 审核轮次", st.session_state.retry_count + 1)

    display_final_result(
        st.session_state.planner_result,
        st.session_state.visual_result,
        st.session_state.review_history,
    )

# =============================================================================
# 页脚
# =============================================================================
st.markdown(
    '<div class="footer-text">灵图营销助手 · 多 Agent 智能图文生成</div>',
    unsafe_allow_html=True,
)
