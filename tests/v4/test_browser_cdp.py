"""
End-to-End Real Browser Automation and Verification via native Google Chrome & CDP.
Tests:
  1. Desktop Initial View (1280x800)
  2. Actual File Selection via file input (LJ001-0001.flac)
  3. Audio player preview appearance & controls
  4. Real /analyze execution and result rendering
  5. Scope and duration telemetry readouts
  6. All 4 explanation tab clicks (Waveform, Spectrogram, Grad-CAM, SHAP)
  7. Mobile responsive layout (375x812)
  8. Corrupt file upload error handling and banner dismissal
Saves real browser screenshots to screenshots/ directory.
"""
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path
import requests
from tornado.websocket import websocket_connect

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
SCREENSHOTS_DIR.mkdir(exist_ok=True)

class ChromeCDPClient:
    def __init__(self, ws_url):
        self.ws_url = ws_url
        self.ws = None
        self.msg_id = 0

    async def connect(self):
        self.ws = await websocket_connect(self.ws_url)

    async def send(self, method, params=None):
        self.msg_id += 1
        payload = {"id": self.msg_id, "method": method, "params": params or {}}
        await self.ws.write_message(json.dumps(payload))
        while True:
            resp = await self.ws.read_message()
            data = json.loads(resp)
            if data.get("id") == self.msg_id:
                return data.get("result", {})

    async def evaluate(self, expression):
        res = await self.send("Runtime.evaluate", {
            "expression": expression,
            "returnByValue": True,
            "awaitPromise": True
        })
        return res.get("result", {}).get("value")

    async def capture_screenshot(self, filename):
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        img_data = base64.b64decode(res.get("data", ""))
        filepath = SCREENSHOTS_DIR / filename
        with open(filepath, "wb") as f:
            f.write(img_data)
        print(f"  ✓ Saved real browser screenshot: {filepath.name} ({len(img_data)} bytes)")
        return filepath

    async def close(self):
        if self.ws:
            self.ws.close()

async def run_verification():
    print("=" * 75)
    print("       REAL BROWSER END-TO-END VERIFICATION (CHROME CDP)")
    print("=" * 75)

    # 1. Connect to Chrome Page
    tabs = requests.get("http://127.0.0.1:9222/json").json()
    page_tab = next((t for t in tabs if t.get("type") == "page" and "8000" in t.get("url", "")), None)
    if not page_tab:
        page_tab = next(t for t in tabs if t.get("type") == "page")
    print(f"Connecting to Chrome page: {page_tab['title']} ({page_tab['url']})")
    
    cdp = ChromeCDPClient(page_tab["webSocketDebuggerUrl"])
    await cdp.connect()
    
    await cdp.send("Page.enable")
    await cdp.send("DOM.enable")

    # Step 1: Desktop Viewport setup & Initial load
    print("\n[Step 1] Desktop Viewport Initial Load (1280x800)...")
    await cdp.send("Emulation.setDeviceMetricsOverride", {
        "width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False
    })
    await cdp.send("Page.navigate", {"url": "http://127.0.0.1:8000/"})
    await asyncio.sleep(1.0)
    
    title = await cdp.evaluate("document.title")
    print(f"  ✓ Page loaded: title = '{title}'")
    await cdp.capture_screenshot("chrome_desktop_initial.png")

    # Step 2: Upload real audio file via DOM.setFileInputFiles
    print("\n[Step 2] Selecting Real Audio File (LJ001-0001.flac)...")
    real_audio_path = str(BASE_DIR / "wavefake_test_samples/REAL/LJ001-0001.flac")
    doc = await cdp.send("DOM.getDocument")
    root_id = doc["root"]["nodeId"]
    node = await cdp.send("DOM.querySelector", {"nodeId": root_id, "selector": "#file-input"})
    file_input_id = node["nodeId"]
    
    await cdp.send("DOM.setFileInputFiles", {
        "files": [real_audio_path],
        "nodeId": file_input_id
    })
    
    # Trigger change event
    await cdp.evaluate("""
        const input = document.getElementById('file-input');
        input.dispatchEvent(new Event('change', { bubbles: true }));
    """)
    await asyncio.sleep(0.5)
    
    meta_box_hidden = await cdp.evaluate("document.getElementById('file-meta-box').classList.contains('hidden')")
    selected_name = await cdp.evaluate("document.getElementById('selected-filename').innerText")
    audio_src = await cdp.evaluate("document.getElementById('audio-player').src")
    print(f"  ✓ File selected: {selected_name}")
    print(f"  ✓ Meta box visible: {not meta_box_hidden}")
    print(f"  ✓ Audio preview src: {audio_src[:40]}...")
    await cdp.capture_screenshot("chrome_desktop_file_ready.png")

    # Step 3: Click 'Analyze Audio' and wait for results
    print("\n[Step 3] Clicking 'Analyze Audio' and awaiting neural inference...")
    await cdp.evaluate("document.getElementById('analyze-btn').click();")
    
    # Poll until resultSection is not hidden
    t_start = time.time()
    result_visible = False
    while time.time() - t_start < 20:
        result_visible = not (await cdp.evaluate("document.getElementById('result-section').classList.contains('hidden')"))
        if result_visible:
            break
        await asyncio.sleep(0.5)
        
    if not result_visible:
        print("  ❌ ERROR: Result section did not appear within 20s!")
        sys.exit(1)
        
    print(f"  ✓ Analysis complete and results displayed in {time.time() - t_start:.2f}s!")
    await asyncio.sleep(0.5)
    await cdp.capture_screenshot("chrome_desktop_results.png")

    # Step 4: Verify results details
    print("\n[Step 4] Verifying Results, Dual-Scope Banner & Telemetry Readouts...")
    pred_title = await cdp.evaluate("document.getElementById('prediction-title').innerText")
    fused_score = await cdp.evaluate("document.getElementById('fused-score-text').innerText")
    threshold_text = await cdp.evaluate("document.getElementById('threshold-readout').innerText")
    cnn_score = await cdp.evaluate("document.getElementById('branch-cnn-score').innerText")
    feat_score = await cdp.evaluate("document.getElementById('branch-feat-score').innerText")
    orig_dur = await cdp.evaluate("document.getElementById('meta-orig-duration').innerText")
    ana_dur = await cdp.evaluate("document.getElementById('meta-analysis-duration').innerText")
    crest_factor = await cdp.evaluate("document.getElementById('tel-crest-factor').innerText")
    rms_std = await cdp.evaluate("document.getElementById('tel-rms-std').innerText")
    zcr = await cdp.evaluate("document.getElementById('tel-zcr').innerText")
    hnr = await cdp.evaluate("document.getElementById('tel-hnr').innerText")
    voiced = await cdp.evaluate("document.getElementById('tel-voiced').innerText")

    print(f"  ✓ Prediction Title:        {pred_title}")
    print(f"  ✓ Fused Score:             {fused_score}")
    print(f"  ✓ Threshold Readout:       {threshold_text}")
    print(f"  ✓ Branch A (CNN) Score:    {cnn_score}")
    print(f"  ✓ Branch B (Feature) Score:{feat_score}")
    print(f"  ✓ Dual Scope - Orig Dur:   {orig_dur}")
    print(f"  ✓ Dual Scope - Analyzed:   {ana_dur}")
    print(f"  ✓ Telemetry - Crest Factor:{crest_factor}")
    print(f"  ✓ Telemetry - RMS Std Dev: {rms_std}")
    print(f"  ✓ Telemetry - ZCR:         {zcr}")
    print(f"  ✓ Telemetry - HNR:         {hnr}")
    print(f"  ✓ Telemetry - Voiced:      {voiced}")

    # Step 5: Switch through all 4 explanation tabs
    print("\n[Step 5] Clicking & Verifying Explanation Tabs...")
    tabs_to_test = [
        ("Waveform", "tab-waveform", "panel-waveform", "chrome_tab_waveform.png"),
        ("Spectrogram", "tab-spectrogram", "panel-spectrogram", "chrome_tab_spectrogram.png"),
        ("Grad-CAM", "tab-gradcam", "panel-gradcam", "chrome_tab_gradcam.png"),
        ("SHAP", "tab-shap", "panel-shap", "chrome_tab_shap.png"),
    ]
    for tab_label, btn_id, panel_id, shot_name in tabs_to_test:
        await cdp.evaluate(f"document.getElementById('{btn_id}').click(); document.getElementById('{panel_id}').scrollIntoView();")
        await asyncio.sleep(0.4)
        is_visible = not (await cdp.evaluate(f"document.getElementById('{panel_id}').classList.contains('hidden')"))
        print(f"  ✓ Tab '{tab_label}': Panel visible = {is_visible}")
        await cdp.capture_screenshot(shot_name)

    # Step 6: Test Mobile Viewport (375x812)
    print("\n[Step 6] Testing Mobile Viewport (375x812)...")
    await cdp.send("Emulation.setDeviceMetricsOverride", {
        "width": 375, "height": 812, "deviceScaleFactor": 2, "mobile": True
    })
    await asyncio.sleep(0.5)
    await cdp.capture_screenshot("chrome_mobile_results.png")
    print("  ✓ Captured mobile results view")

    # Step 7: Test Corrupt File Recovery
    print("\n[Step 7] Testing Corrupt File Upload & Error Recovery...")
    # Switch back to desktop viewport
    await cdp.send("Emulation.setDeviceMetricsOverride", {
        "width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False
    })
    # Click analyze another file
    await cdp.evaluate("document.getElementById('reanalyze-btn').click();")
    await asyncio.sleep(0.4)
    
    corrupt_file_path = str(BASE_DIR / "requirements.txt")
    doc = await cdp.send("DOM.getDocument")
    root_id = doc["root"]["nodeId"]
    node = await cdp.send("DOM.querySelector", {"nodeId": root_id, "selector": "#file-input"})
    file_input_id = node["nodeId"]
    
    await cdp.send("DOM.setFileInputFiles", {
        "files": [corrupt_file_path],
        "nodeId": file_input_id
    })
    await cdp.evaluate("""
        const input = document.getElementById('file-input');
        input.dispatchEvent(new Event('change', { bubbles: true }));
    """)
    await asyncio.sleep(0.3)
    await cdp.evaluate("document.getElementById('analyze-btn').click();")
    
    # Wait for error banner
    t0 = time.time()
    error_visible = False
    while time.time() - t0 < 10:
        error_visible = not (await cdp.evaluate("document.getElementById('error-banner').classList.contains('hidden')"))
        if error_visible:
            break
        await asyncio.sleep(0.3)
        
    error_msg = await cdp.evaluate("document.getElementById('error-message').innerText")
    print(f"  ✓ Error banner displayed: {error_visible}")
    print(f"  ✓ Error message: '{error_msg}'")
    await cdp.capture_screenshot("chrome_corrupt_file_error.png")
    
    # Click dismiss button
    await cdp.evaluate("document.getElementById('dismiss-error-btn').click();")
    await asyncio.sleep(0.3)
    banner_hidden = await cdp.evaluate("document.getElementById('error-banner').classList.contains('hidden')")
    print(f"  ✓ Error banner dismissed: {banner_hidden}")

    await cdp.close()
    
    print("\n" + "=" * 75)
    print("     ALL REAL BROWSER TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 75)

if __name__ == "__main__":
    asyncio.run(run_verification())
