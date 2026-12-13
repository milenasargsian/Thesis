"""Streamlit interface: record sessions (webcam + dots to click), run the models, see the comparison.

    streamlit run app_streamlit.py

Tab 1 Record   - webcam stream (streamlit-webrtc) + a dot area; click each dot while looking at it. Sessions are saved in the
                 same format as the HTML collector (meta.interface = "streamlit"), so evaluate.py treats both identically.
Tab 2 Extract  - runs every gaze model on the saved frames (needs the model packages / weights, see README).
Tab 3 Results  - model comparison, ensembles, few-point calibration, head movement, drift, and HTML-vs-Streamlit verdict.

The dot area is NOT the whole screen: measure its real width with a ruler and type it in (the height follows the aspect ratio).
For the most faithful test press F11 (browser full screen) and use the widest dot area.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from Thesis.initial.gazelab.session_io import FrameRing, SessionWriter, build_plan, draw_screen

ROOT = Path(__file__).parent.resolve()
st.set_page_config(page_title="Webcam eye tracking: model comparison", layout="wide")


@st.cache_resource
def get_ring() -> FrameRing:
    return FrameRing()


def tab_record() -> None:
    from streamlit_image_coordinates import streamlit_image_coordinates
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    import av

    ring = get_ring()
    S = st.session_state
    st.subheader("Record a session")
    data_dir = Path(st.sidebar.text_input("Data folder", str(ROOT / "data")))

    with st.expander("Session setup", expanded="writer" not in S):
        c = st.columns(4)
        participant = c[0].text_input("Participant id", "p1")
        lighting = c[1].selectbox("Lighting", ["normal", "dim", "bright"])
        glasses = c[2].selectbox("Glasses", ["no", "yes"])
        head = c[3].selectbox("Head", ["still", "moving"])
        c = st.columns(4)
        w_cm = c[0].number_input("Dot-area width (cm, measured)", 5.0, 80.0, 28.0, 0.5)
        dist = c[1].number_input("Eye-to-screen distance (cm)", 20.0, 150.0, 60.0, 1.0)
        rounds = c[2].number_input("Calibration rounds (9 dots each)", 1, 5, 2)
        n_test = c[3].number_input("Test dots", 5, 60, 20)
        c = st.columns(3)
        probe_min = c[0].number_input("Long-session probes: minutes (0 = off)", 0.0, 30.0, 0.0, 1.0)
        probe_every = c[1].number_input("Seconds between probe dots", 8, 120, 20)
        disp_w = c[2].slider("Dot-area width on screen (px)", 600, 1400, 1000, 50)
        aspect = 16 / 9
        h_cm = w_cm / aspect
        st.caption(f"Dot area = {w_cm:.1f} x {h_cm:.1f} cm. A wrong width scales every error, so measure it. "
                   "For the long-session mode work normally between dots (read, shift in your chair): that is what produces drift.")

    ctx = webrtc_streamer(key="cam", mode=WebRtcMode.SENDRECV, media_stream_constraints={"video": {"width": 1280, "height": 720}, "audio": False},
                          video_frame_callback=lambda f: (ring.push(f.to_ndarray(format="bgr24")), f)[1],
                          rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}, async_processing=True,
                          video_html_attrs={"style": {"width": "260px"}, "autoPlay": True, "muted": True})
    live = ctx.state.playing and ring.age() < 2
    st.caption(f"Camera: {'OK, %.0f fps, %dx%d' % (ring.fps(), *ring.size) if live else 'press START above and allow the camera'}")

    if "writer" not in S:
        if st.button("Start session", type="primary", disabled=not live):
            plan = build_plan(rounds, n_test, probe_min, probe_every, seed=int(time.time()) % 10000)
            meta = {"interface": "streamlit", "participant": participant, "probe_minutes": probe_min, "probe_every_s": probe_every,
                    "conditions": {"lighting": lighting, "glasses": glasses, "head": head},
                    "screen": {"w_cm": w_cm, "h_cm": h_cm, "dist_cm": dist, "disp_px": disp_w},
                    "camera": {"w": ring.size[0], "h": ring.size[1]}, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
            S.update(writer=SessionWriter(data_dir, meta), plan=plan, pos=0, last_click=None, disp_w=disp_w, w_cm=w_cm, wait_until=None, wait_done=False, hits=0, miss=0)
            st.rerun()
        return

    writer: SessionWriter = S.writer
    plan, pos = S.plan, S.pos
    if pos >= len(plan):
        st.success(f"Session {writer.sid} saved with {writer.n} clicks. Go to the Extract tab, then Results.")
        if st.button("Start another session"):
            for k in ("writer", "plan", "pos", "last_click", "wait_until", "wait_done"):
                S.pop(k, None)
            st.rerun()
        return

    step = plan[pos]
    if not ctx.state.playing:
        st.warning("The camera stopped: press START again (the session continues)."); return

    @st.fragment(run_every=1.0 if (step.get("wait_s") and S.wait_until is None or (S.wait_until and time.time() < S.wait_until)) else None)
    def dot_panel() -> None:
        step = plan[S.pos]
        nc = sum(p["phase"] == "calib" for p in plan); nt = sum(p["phase"] == "test" for p in plan)
        label = (f"Calibration {S.pos + 1}/{nc}" if step["phase"] == "calib" else f"Test {S.pos - nc + 1}/{nt}" if step["phase"] == "test"
                 else f"Probe {S.pos - nc - nt + 1}/{len(plan) - nc - nt}")
        st.progress(S.pos / len(plan), text=f"{label}  -  look at the centre of the dot, then click it")
        if step.get("wait_s"):
            if S.wait_until is None:
                S.wait_until = time.time() + step["wait_s"]
            left = S.wait_until - time.time()
            if left > 0:
                st.image(draw_screen(S.disp_w, int(S.disp_w * 9 / 16), None, text=f"Long-session phase: work normally.\nNext dot in {int(left) + 1} s."))
                return
            if not S.wait_done:                            # leave the 1-second refresh mode before showing the clickable dot
                S.wait_done = True
                st.rerun()
        h = int(S.disp_w * 9 / 16)
        img = draw_screen(S.disp_w, h, step)
        got = streamlit_image_coordinates(img, key=f"dot{S.pos}", width=S.disp_w)
        if got and got.get("unix_time") != S.last_click:
            S.last_click = got.get("unix_time")
            now = time.time()
            u, v = got["x"] / got["width"], got["y"] / got["height"]
            sc = S.writer
            off_cm = float(np.hypot((u - step["u"]) * S.w_cm, (v - step["v"]) * S.w_cm * 9 / 16))
            if off_cm > 1.8:                                   # clicked beside the dot: not a valid gaze label
                S.miss += 1
                st.warning("Click closer to the dot centre.")
                return
            n = sc.add_click(step, {"u": u, "v": v, "off_cm": off_cm, "off_px": off_cm * S.disp_w / S.w_cm},
                             ring.window(now - 0.9, now + 0.0), now)
            if n == 0:
                st.error("No camera frames were captured for that click.")
            S.pos += 1; S.wait_until = None; S.wait_done = False; S.hits += 1
            st.rerun()

    dot_panel()


def tab_extract() -> None:
    from Thesis.initial.gazelab.models import FRAME_MODELS
    st.subheader("Run the gaze models on the saved frames")
    data = Path(st.text_input("Data folder", str(ROOT / "data"), key="ex_data"))
    sessions = [d for d in sorted(data.iterdir()) if (d / "clicks.jsonl").exists()] if data.exists() else []
    if not sessions:
        st.info("No sessions yet."); return
    st.dataframe(pd.DataFrame([{"session": d.name, "features": (d / "features.npz").exists(),
                                "interface": __import__("json").loads((d / "meta.json").read_text()).get("interface", "html")} for d in sessions]))
    c = st.columns(3)
    models = c[0].multiselect("Models", FRAME_MODELS, FRAME_MODELS)
    device = c[1].selectbox("Device", ["cpu", "cuda"])
    w = c[2].text_input("L2CS weights", str(ROOT / "models" / "L2CSNet_gaze360.pkl"))
    force = st.checkbox("Recompute everything")
    if st.button("Run extraction", type="primary"):
        from Thesis.initial.extract import extract_session
        bar = st.progress(0.0)
        for i, d in enumerate(sessions):
            try:
                with st.spinner(f"{d.name}"):
                    extract_session(d, models, device, w, force)
            except Exception as exc:  # noqa: BLE001
                st.error(f"{d.name}: {exc}")
            bar.progress((i + 1) / len(sessions))
        st.success("Done (models that failed to load are listed in the terminal).")


def tab_results() -> None:
    from Thesis.initial.evaluate import write_outputs
    from Thesis.initial.gazelab.analysis import analyse
    from Thesis.initial.gazelab.data import load_all
    from Thesis.initial.gazelab.plots import all_figures

    st.subheader("Model comparison")
    c = st.columns([3, 2, 1])
    data = Path(c[0].text_input("Data folder", str(ROOT / "data"), key="rs_data"))
    iface = c[1].selectbox("Sessions from", ["both interfaces", "html", "streamlit"])
    fast = c[2].checkbox("Fast", False)
    if st.button("Run comparison", type="primary"):
        ds = [d for d in load_all(data) if (d.phase == "test").any() and (d.phase == "calib").any()]
        if iface != "both interfaces":
            ds = [d for d in ds if d.interface == iface]
        if not ds:
            st.error("No usable sessions (need calibration + test clicks)."); return
        models = sorted(set.intersection(*[set(d.F) for d in ds]))
        if len(models) < 2:
            st.error(f"Need >= 2 models extracted in every session, found {models}. Use the Extract tab."); return
        bar = st.progress(0.0)
        S = st.session_state
        S.res = analyse(ds, models, progress=lambda m, f: bar.progress(min(f, 1.0), text=m), fast=fast)
        S.res_dir = ROOT / "results"
        write_outputs(S.res, S.res_dir)
        bar.empty()
    r = st.session_state.get("res")
    if r is None:
        st.info("Record sessions, extract the models, then run the comparison."); return
    st.success(f"{r.n_sessions} sessions, models: {', '.join(r.models)}")
    st.markdown("### Verdict (computed from the tables)")
    st.markdown(r.verdict)
    st.markdown("### Accuracy, precision, speed")
    cols = ["label", "clicks", "mean_cm", "ci95_lo", "ci95_hi", "median_cm", "p90_cm", "mean_deg", "jitter_cm", "frames_with_output_%", "fps"]
    st.dataframe(r.summary[cols].round(2), hide_index=True, width="stretch")
    figs = all_figures(r)
    order = [("accuracy_bar", "Accuracy"), ("error_cdf", "Error distribution"), ("calibration_points", "Calibration dots needed"),
             ("head_movement", "Head movement"), ("drift_over_time", "Drift over a long session"), ("by_condition", "Conditions"),
             ("pred_vs_target", "Predictions vs targets"), ("interface", "HTML vs Streamlit")]
    for key, title in order:
        if key in figs:
            st.markdown(f"### {title}")
            st.pyplot(figs[key])
    if len(r.interface):
        st.markdown("### Interface comparison"); st.dataframe(r.interface.round(2), hide_index=True)
    if len(r.significance):
        st.markdown("### Significance vs best"); st.dataframe(r.significance, hide_index=True)
    for n in r.notes:
        st.caption(n)
    rep = (st.session_state.res_dir / "report.md")
    if rep.exists():
        st.download_button("Download report.md", rep.read_bytes(), "report.md")
    st.caption(f"All tables and figures are also saved in {st.session_state.res_dir}")


def main() -> None:
    st.title("Webcam eye tracking: model comparison")
    a, b, c = st.tabs(["1 Record", "2 Extract models", "3 Results"])
    with a:
        if os.environ.get("GAZE_APP_NO_CAMERA"):          # used by the automated test: the WebRTC component needs a real browser
            st.info("Camera disabled (GAZE_APP_NO_CAMERA).")
        else:
            tab_record()
    with b:
        tab_extract()
    with c:
        tab_results()


main()
