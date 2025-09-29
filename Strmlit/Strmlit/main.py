import streamlit as st
from datetime import datetime
import time
import os
import json
import urllib.request
import urllib.error
import urllib.parse
from typing import Optional, Tuple, Dict, Any


st.set_page_config(
    page_title="AI Chatbot",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------- Load .env file (robust) ---------
_loaded_env = False
try:
    from dotenv import load_dotenv  # type: ignore
    if load_dotenv():
        _loaded_env = True
    import pathlib
    _here = pathlib.Path(__file__).resolve().parent
    if load_dotenv(_here / ".env"):
        _loaded_env = True
    if load_dotenv(_here.parent / ".env"):
        _loaded_env = True
except ImportError:
    import pathlib
    def _manual_load_env(path: "os.PathLike[str]") -> bool:
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())
            return True
        except Exception:
            return False
    cwd_env = _manual_load_env(pathlib.Path.cwd() / ".env")
    here = pathlib.Path(__file__).resolve().parent
    here_env = _manual_load_env(here / ".env")
    parent_env = _manual_load_env(here.parent / ".env")
    _loaded_env = any([cwd_env, here_env, parent_env])

# --------- Initialize session state ---------
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi! I'm your AI assistant. How can I help you today?", "time": datetime.now().strftime("%H:%M")}
    ]

# --------- Enhanced Sidebar ---------
with st.sidebar:
    st.header("AI Settings")
    
    # Model selection with descriptions
    model_options = {
        "Placeholder-AI": "Simple test model",
        "Echo-Bot": "Echoes your input",
        "OpenAI": "GPT-4o-mini (requires API key)",
        "Gemini": "Gemini 1.5 Flash (requires API key)"
    }
    
    model = st.selectbox(
        "Select Model", 
        list(model_options.keys()), 
        index=0,
        help="Choose your preferred AI model"
    )
    st.caption(f"{model_options[model]}")
    
    # Enhanced API key status
    if model == "OpenAI":
        _has_key = bool(os.getenv("OPENAI_API_KEY"))
        st.caption(f"OPENAI_API_KEY: {'loaded' if _has_key else 'missing'}" + (" (via .env)" if _loaded_env else ""))
        if not _has_key:
            st.info("Add OPENAI_API_KEY to your .env file to use OpenAI models")
    elif model == "Gemini":
        _has_key = bool(os.getenv("GEMINI_API_KEY"))
        st.caption(f"GEMINI_API_KEY: {'loaded' if _has_key else 'missing'}" + (" (via .env)" if _loaded_env else ""))
        if not _has_key:
            st.info("Add GEMINI_API_KEY to your .env file to use Gemini models")

    st.divider()
    
    # Enhanced ComfyUI settings
    st.subheader("Image Generation")
    comfy_base_url = st.text_input(
        "ComfyUI Base URL", 
        value=os.getenv("COMFYUI_URL", "http://127.0.0.1:8188"), 
        help="ComfyUI API base URL (make sure ComfyUI is running)"
    )
    
    enable_comfy_block = st.checkbox(
        "Enable image generation", 
        value=True,
        help="Generate images using ComfyUI workflow"
    )
    
    # Test ComfyUI connection
    if enable_comfy_block:
        if st.button("Test ComfyUI Connection", help="Check if ComfyUI is reachable"):
            try:
                with urllib.request.urlopen(f"{comfy_base_url.rstrip('/')}/system_stats", timeout=5) as resp:
                    if resp.status == 200:
                        st.success("ComfyUI is reachable!")
                    else:
                        st.error(f"ComfyUI responded with status {resp.status}")
            except Exception as e:
                st.error(f"Cannot reach ComfyUI: {str(e)[:100]}")

    st.divider()
    
    # Simple clear chat button
    if st.button("Clear Chat", help="Clear conversation history"):
        st.session_state["messages"] = [
            {"role": "assistant", "content": "Chat cleared. How can I help now?", "time": datetime.now().strftime("%H:%M")}
        ]
        st.rerun()

# --------- Main interface ---------
st.title("AI Chatbot")
st.caption("Powered by multiple AI models with image generation capabilities")

# --------- Enhanced response generator ---------
def _get_openai_api_key() -> Optional[str]:
    key = os.getenv("OPENAI_API_KEY")
    if key and key.strip() and key != "sk-your_openai_api_key_here":
        return key
    return None

def _get_gemini_api_key() -> Optional[str]:
    key = os.getenv("GEMINI_API_KEY")
    if key and key.strip() and key != "your_gemini_api_key_here":
        return key
    return None

def generate_response(user_message: str, model_name: str) -> str:
    """Enhanced response generation with better error handling"""
    if model_name == "Echo-Bot":
        return f"You said: **{user_message}**"
    
    if model_name == "Placeholder-AI":
        responses = [
            f"That's an interesting point about '{user_message}'. Let me think...",
            f"Regarding '{user_message}', here's what I think...",
            f"You've asked about '{user_message}'. This is a placeholder response.",
        ]
        import random
        return random.choice(responses)
    
    if model_name == "OpenAI":
        key = _get_openai_api_key()
        if not key:
            return "⚠️ No OpenAI API key found. Add OPENAI_API_KEY to a .env file near the app."
        
        try:
            # Improved context management
            history = st.session_state.get("messages", [])[-10:]  # Keep last 10 messages
            chat_messages = [
                {"role": m["role"], "content": m["content"]}
                for m in history
                if m["role"] in ("user", "assistant") and "content" in m
            ]
            
            if not chat_messages or chat_messages[-1]["content"] != user_message:
                chat_messages.append({"role": "user", "content": user_message})

            payload = json.dumps({
                "model": "gpt-4o-mini",
                "messages": chat_messages,
                "temperature": 0.7,
                "max_tokens": 1500,
                "stream": False,
            }).encode("utf-8")

            req = urllib.request.Request(
                url="https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                method="POST",
            )
            
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
                
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8")
            except Exception:
                pass
                
            if e.code == 429:
                if "insufficient_quota" in body:
                    return "⚠️ OpenAI quota exceeded. Check your billing or try another API key."
                return "⚠️ OpenAI rate limit reached. Please wait a moment and try again."
            elif e.code == 401:
                return "⚠️ Invalid OpenAI API key. Please check your OPENAI_API_KEY."
            else:
                return f"⚠️ OpenAI API error ({e.code}): {body[:200]}..."
                
        except Exception as e:
            return f"⚠️ Failed to call OpenAI API: {str(e)[:200]}..."
    
    if model_name == "Gemini":
        key = _get_gemini_api_key()
        if not key:
            return "⚠️ No Gemini API key found. Add GEMINI_API_KEY to a .env file near the app."
        
        try:
            history = st.session_state.get("messages", [])[-10:]
            contents = []
            
            for m in history:
                if "content" in m:
                    role = "user" if m["role"] == "user" else "model"
                    contents.append({"role": role, "parts": [{"text": m["content"]}]})
            
            if not contents or contents[-1].get("role") != "user" or contents[-1]["parts"][0]["text"] != user_message:
                contents.append({"role": "user", "parts": [{"text": user_message}]})

            payload = json.dumps({
                "contents": contents,
                "generationConfig": {
                    "temperature": 0.7,
                    "maxOutputTokens": 1500,
                }
            }).encode("utf-8")

            model_id = "gemini-1.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={key}"
            req = urllib.request.Request(
                url=url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                candidates = data.get("candidates", [])
                
                if not candidates:
                    return "⚠️ No response from Gemini."
                    
                parts = (candidates[0].get("content") or {}).get("parts") or []
                if not parts or not parts[0].get("text"):
                    return "⚠️ Empty response from Gemini."
                    
                return parts[0]["text"].strip()
                
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8")
            except Exception:
                pass
                
            if e.code == 400:
                return "⚠️ Invalid request to Gemini API. Check your message content."
            elif e.code == 403:
                return "⚠️ Gemini API access denied. Check your API key permissions."
            else:
                return f"⚠️ Gemini API error ({e.code}): {body[:200]}..."
                
        except Exception as e:
            return f"⚠️ Failed to call Gemini API: {str(e)[:200]}..."

    return "⚠️ Unknown model selected. Please choose a valid model."

# --------- Enhanced ComfyUI helpers ---------
def _load_comfy_workflow() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Load ComfyUI workflow with better error handling"""
    try:
        here = os.path.dirname(__file__)
        wf_path = os.path.join(here, "comfy_workflow.json")
        if os.path.exists(wf_path):
            with open(wf_path, "r", encoding="utf-8") as f:
                workflow = json.load(f)
                return workflow, wf_path
    except json.JSONDecodeError as e:
        st.error(f"Invalid JSON in comfy_workflow.json: {e}")
    except Exception as e:
        st.error(f"Error loading workflow: {e}")
    return None, None

def _inject_prompt_into_workflow(workflow: Dict[str, Any], prompt_text: str) -> Dict[str, Any]:
    """Inject prompt into ComfyUI workflow with improved node detection"""
    nodes = workflow.get("prompt") if "prompt" in workflow else workflow
    modified = False
    
    try:
        # Try CLIPTextEncode nodes first
        for node_id, node in list(nodes.items()):
            if isinstance(node, dict) and node.get("class_type") == "CLIPTextEncode":
                if "inputs" in node:
                    node["inputs"]["text"] = prompt_text
                    modified = True
        
        # Fallback: any node with text input
        if not modified:
            for node_id, node in list(nodes.items()):
                if (isinstance(node, dict) and 
                    "inputs" in node and 
                    isinstance(node["inputs"], dict) and 
                    "text" in node["inputs"]):
                    node["inputs"]["text"] = prompt_text
                    modified = True
                    break
                    
        if not modified:
            st.warning("Could not find text input node in workflow. Check your comfy_workflow.json")
            
    except Exception as e:
        st.error(f"Error modifying workflow: {e}")
    
    return workflow

def comfy_generate_image(prompt_text: str, base_url: str) -> Tuple[Optional[str], str]:
    """Enhanced ComfyUI image generation"""
    wf, wf_path = _load_comfy_workflow()
    if not wf:
        return None, "No valid comfy_workflow.json found. Export your workflow from ComfyUI and place it next to this script."
    
    wf = _inject_prompt_into_workflow(wf, prompt_text)
    payload_prompt = wf.get("prompt", wf)
    
    try:
        data = json.dumps({"prompt": payload_prompt}).encode("utf-8")
        req = urllib.request.Request(
            url=f"{base_url.rstrip('/')}/prompt",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        
        with urllib.request.urlopen(req, timeout=30) as resp:
            enq = json.loads(resp.read().decode("utf-8"))
            
        prompt_id = enq.get("prompt_id")
        if not prompt_id:
            return None, "ComfyUI did not return a prompt_id."
        
        # Enhanced polling with progress feedback
        start = time.time()
        timeout_s = 120  # Increased timeout
        
        while time.time() - start < timeout_s:
            try:
                with urllib.request.urlopen(f"{base_url.rstrip('/')}/history/{prompt_id}", timeout=10) as r:
                    hist = json.loads(r.read().decode("utf-8"))
            except Exception:
                time.sleep(1.0)
                continue
                
            if not hist:
                time.sleep(1.0)
                continue
                
            item = hist.get(prompt_id) or {}
            outputs = item.get("outputs") or {}
            
            for node_id, node_out in outputs.items():
                images = node_out.get("images") or []
                if images:
                    img = images[0]
                    filename = img.get("filename")
                    subfolder = img.get("subfolder", "")
                    img_type = img.get("type", "output")
                    
                    if filename:
                        view_url = f"{base_url.rstrip('/')}/view?filename={urllib.parse.quote(filename)}&subfolder={urllib.parse.quote(subfolder)}&type={urllib.parse.quote(img_type)}"
                        return view_url, ""
                        
            time.sleep(1.0)
            
        return None, f"⏱Timed out after {timeout_s}s waiting for ComfyUI image."
        
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8")
        except Exception:
            body = str(e)
        return None, f"ComfyUI API error ({e.code}): {body[:300]}"
    except Exception as e:
        return None, f"Failed to call ComfyUI: {str(e)[:300]}"

# --------- Enhanced streaming ---------
def should_generate_image(text: str) -> bool:
    """Simple heuristic to detect if user wants an image generated"""
    image_keywords = [
        'generate', 'create', 'make', 'draw', 'paint', 'show me', 'image of', 
        'picture of', 'photo of', 'illustration of', 'artwork of', 'render',
        'visualize', 'design', 'sketch', 'art', 'painting', 'drawing'
    ]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in image_keywords)

def stream_text(text: str, delay_s: float = 0.03):
    """Yield text word-by-word to simulate streaming output."""
    for word in text.split():
        yield word + " "
        time.sleep(delay_s)

# --------- Enhanced chat display ---------
for idx, message in enumerate(st.session_state["messages"]):
    with st.chat_message(message["role"]):
        content = message.get("content", "")
        image_url = message.get("image_url")
        
        # Enhanced message display
        if content:
            st.markdown(content)
            
        if image_url:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.image(image_url, caption="Generated Image", use_column_width=True)
            with col2:
                st.markdown(f"🎨 **Generated at:**  \n{message.get('time', 'Unknown')}")
        
        # Message metadata
        if "time" in message:
            st.caption(f"{message['time']}")

# --------- Enhanced input handling ---------
# Main chat input - handles both text and image prompts
if enable_comfy_block:
    user_prompt = st.chat_input("Ask me anything or describe an image to generate...")
else:
    user_prompt = st.chat_input("Ask me anything...")

# Process user input
if user_prompt:
    user_time = datetime.now().strftime("%H:%M")
    st.session_state["messages"].append({
        "role": "user", 
        "content": user_prompt, 
        "time": user_time
    })
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_prompt)
        st.caption(f"{user_time}")

    # Generate AI response
    with st.chat_message("assistant"):
        status = st.status("AI is thinking...", expanded=False)
        
        with status:
            st.write(f"Using model: **{model}**")
            if enable_comfy_block and should_generate_image(user_prompt):
                st.write(f"Image generation detected: *{user_prompt[:50]}...*")
        
        # Generate response
        reply_text = generate_response(user_prompt, model)
        
        status.update(label="Generating response...", state="running")
        response_placeholder = st.empty()
        
        # Stream the response
        streamed_text = ""
        for chunk in stream_text(reply_text):
            streamed_text += chunk
            response_placeholder.markdown(streamed_text)
        
        status.update(label="Response complete", state="complete")
        assistant_time = datetime.now().strftime("%H:%M")
        st.caption(f" {assistant_time}")

    # Prepare assistant message
    assistant_message = {
        "role": "assistant", 
        "content": reply_text, 
        "time": assistant_time
    }

    # Enhanced ComfyUI image generation
    if enable_comfy_block and should_generate_image(user_prompt):
        with st.chat_message("assistant"):
            st.markdown(f"Generating image: *{user_prompt}*")
            
            # Enhanced progress tracking
            status_box = st.status("Connecting to ComfyUI...", expanded=True)
            progress_col, info_col = st.columns([2, 1])
            
            with progress_col:
                progress_bar = st.progress(0)
                stage_text = st.empty()
                
            with info_col:
                elapsed_box = st.empty()
                eta_box = st.empty()

            start_time = time.time()
            
            try:
                # Load and prepare workflow
                stage_text.text("Loading workflow...")
                wf, wf_path = _load_comfy_workflow()
                
                if not wf:
                    st.error("No valid ComfyUI workflow found")
                    status_box.update(label="Image generation failed", state="error")
                else:
                    progress_bar.progress(0.1)
                    
                    # Submit to ComfyUI
                    stage_text.text("Submitting to ComfyUI...")
                    wf = _inject_prompt_into_workflow(wf, user_prompt)
                    
                    payload_prompt = wf.get("prompt", wf)
                    data = json.dumps({"prompt": payload_prompt}).encode("utf-8")
                    
                    req = urllib.request.Request(
                        url=f"{comfy_base_url.rstrip('/')}/prompt",
                        data=data,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        enq = json.loads(resp.read().decode("utf-8"))
                    
                    prompt_id = enq.get("prompt_id")
                    if not prompt_id:
                        st.error("ComfyUI did not return a prompt_id")
                        status_box.update(label="Image generation failed", state="error")
                    else:
                        progress_bar.progress(0.2)
                        stage_text.text(f"Queued (ID: {prompt_id[:8]}...)")
                        status_box.update(label="Waiting for ComfyUI...", state="running")
                        
                        # Enhanced polling loop
                        timeout_s = 120
                        poll_interval = 1.0
                        got_image = False
                        
                        for tick in range(int(timeout_s / poll_interval)):
                            elapsed = time.time() - start_time
                            elapsed_box.metric("Elapsed", f"{elapsed:.0f}s")
                            
                            # Estimate ETA (rough)
                            if tick > 5:
                                avg_time_per_tick = elapsed / (tick + 1)
                                remaining_ticks = max(0, (timeout_s / poll_interval) - tick)
                                eta = remaining_ticks * avg_time_per_tick
                                eta_box.metric("ETA", f"~{eta:.0f}s")
                            
                            progress = min(0.2 + (tick / (timeout_s / poll_interval)) * 0.6, 0.8)
                            progress_bar.progress(progress)
                            
                            # Poll ComfyUI
                            try:
                                with urllib.request.urlopen(f"{comfy_base_url.rstrip('/')}/history/{prompt_id}", timeout=10) as r:
                                    hist = json.loads(r.read().decode("utf-8"))
                            except Exception:
                                time.sleep(poll_interval)
                                continue
                            
                            if not hist:
                                time.sleep(poll_interval)
                                continue
                            
                            # Check for completed images
                            item = hist.get(prompt_id) or {}
                            outputs = item.get("outputs") or {}
                            
                            for node_id, node_out in outputs.items():
                                images = node_out.get("images") or []
                                if images:
                                    img = images[0]
                                    filename = img.get("filename")
                                    subfolder = img.get("subfolder", "")
                                    img_type = img.get("type", "output")
                                    
                                    if filename:
                                        # Found image!
                                        progress_bar.progress(1.0)
                                        stage_text.text("Image ready!")
                                        
                                        image_url = f"{comfy_base_url.rstrip('/')}/view?filename={urllib.parse.quote(filename)}&subfolder={urllib.parse.quote(subfolder)}&type={urllib.parse.quote(img_type)}"
                                        
                                        # Display image
                                        st.image(image_url, caption=f"Generated: {user_prompt[:100]}{'...' if len(user_prompt) > 100 else ''}", use_column_width=True)
                                        
                                        # Add to message
                                        assistant_message["image_url"] = image_url
                                        got_image = True
                                        break
                            
                            if got_image:
                                break
                                
                            time.sleep(poll_interval)
                        
                        if got_image:
                            final_elapsed = time.time() - start_time
                            status_box.update(label=f"Image generated in {final_elapsed:.1f}s!", state="complete")
                        else:
                            status_box.update(label="Generation timed out", state="error")
                            st.warning("Image generation took too long. ComfyUI might be busy or the workflow is complex.")
                            
            except urllib.error.HTTPError as e:
                try:
                    body = e.read().decode("utf-8")
                except Exception:
                    body = str(e)
                st.error(f"ComfyUI API error: {body[:200]}...")
                status_box.update(label="API error", state="error")
                
            except Exception as e:
                st.error(f"Error: {str(e)[:200]}...")
                status_box.update(label="Generation failed", state="error")

    # Save assistant message
    st.session_state["messages"].append(assistant_message)

# --------- Footer ---------
st.divider()
st.caption("💡 **Tips:** Use descriptive prompts for better AI responses. For images, use keywords like 'generate', 'create', 'draw' or 'show me' followed by your description.")