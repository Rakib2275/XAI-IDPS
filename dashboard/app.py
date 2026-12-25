"""Live SOC Dashboard: World Attack Map, Incident Feed, Tier 2 HitL Queue, Blocked IPs."""

import os
import sys
import json
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LIVE_DIR = os.path.join(ROOT_DIR, "3_Live_XAI_IDPS")
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from database import init_db, get_recent_alerts, get_blocked_ips, update_alert_action
from module4_prevention.blocker import PreventionEngine

st.set_page_config(page_title="XAI-IDPS Live SOC Dashboard", layout="wide")
init_db()
blocker = PreventionEngine()


def _safe_json_load(text: str) -> dict:
    try:
        val = json.loads(text or "{}")
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


@st.cache_resource
def load_xai_tools():
    from module1_detection.ai_engine import AIEngine
    from module3_xai_engine.explainer import XAIExplainer

    ai = AIEngine()
    exp = XAIExplainer(ai.model, ai.feature_names, ai.class_names)
    return ai, exp


st.title("XAI-IDPS — Real-Time Explainable Threat Dashboard")

with st.sidebar:
    st.header("SOC Controls")
    limit = st.slider("Recent alerts to load", 20, 300, 100, step=10)
    auto_refresh = st.checkbox("Auto-refresh every 3s", value=False)
    if st.button("Refresh Now", use_container_width=True):
        st.rerun()
    st.divider()
    st.caption("Tier 1: >=95% or Virus (Auto-Block)")
    st.caption("Tier 2: 70%-94% (HitL Review)")
    st.caption("Tier 3: <70% (Monitor Only)")

alerts = get_recent_alerts(limit=limit)
blocked = get_blocked_ips(active_only=True)

tab_live, tab_hitl, tab_blocks = st.tabs(
    ["Live SOC Overview", "Tier 2 HitL Queue", "Blocked IPs"]
)

with tab_live:
    if not alerts:
        st.info(
            "No alerts in logs/alerts.db yet. Start target_webapp.py and run simulate_attacks.py "
            "(or traffic_capture.py --mode replay) to stream alerts."
        )
    else:
        df = pd.DataFrame(alerts)
        df["conf_pct"] = (df["confidence"] * 100.0).round(1)
        df["marker_size"] = df["conf_pct"].fillna(1.0).clip(lower=1.0)

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Alerts", len(df))
        c2.metric("Active Blocked", len(blocked))
        c3.metric("Tier 1 Auto", int((df["tier"] == "TIER 1").sum()))
        c4.metric("Tier 2 HitL", int((df["action_taken"] == "PENDING_HITL").sum()))
        c5.metric("Malware Hits", int(df["malware_family"].notna().sum()))
        c6.metric("Avg Detect (ms)", f"{df['detect_latency_ms'].mean():.2f}")

        map_df = df[(df["latitude"] != 0.0) | (df["longitude"] != 0.0)].copy()
        if not map_df.empty:
            st.subheader("Global Attack Origin Map")
            fig_map = px.scatter_geo(
                map_df,
                lat="latitude",
                lon="longitude",
                color="attack_type",
                hover_name="source_ip",
                hover_data=[
                    "country",
                    "city",
                    "device_os",
                    "browser_tool",
                    "tier",
                    "action_taken",
                    "conf_pct",
                ],
                size="marker_size",
                projection="natural earth",
            )
            fig_map.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_map, use_container_width=True)

        st.subheader("Live Incident Feed")
        cols = [
            "id",
            "timestamp",
            "source_ip",
            "attack_type",
            "conf_pct",
            "country",
            "city",
            "device_os",
            "browser_tool",
            "malware_family",
            "tier",
            "action_taken",
        ]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Alert Forensics & XAI Drill-Down")
        options = {
            f"#{r['id']} | {r['tier']} | {r['attack_type']} ({r['confidence']*100:.1f}%) — {r['source_ip']} [{r['action_taken']}]": r
            for r in alerts
        }
        chosen = options[st.selectbox("Select alert", list(options.keys()))]

        left, right = st.columns([1.0, 1.35])
        with left:
            st.markdown("**Attacker Profile Card**")
            st.write(f"- **Source IP:** `{chosen['source_ip']}`")
            st.write(f"- **Location:** {chosen['city']}, {chosen['country']}")
            st.write(f"- **ISP / Org:** {chosen['isp']}")
            st.write(f"- **AbuseIPDB Score:** {chosen['abuse_score']}/100")
            st.write(f"- **Device / OS:** {chosen['device_os']}")
            st.write(f"- **Browser / Tool:** {chosen['browser_tool']}")
            st.write(f"- **Malware Family:** `{chosen['malware_family'] or 'None'}`")
            st.write(
                f"- **Latency:** Detect `{chosen['detect_latency_ms']:.2f} ms` | "
                f"Mitigate `{chosen['mitigation_latency_ms']:.2f} ms`"
            )
            b1, b2 = st.columns(2)
            if b1.button(
                "Block IP",
                type="primary",
                use_container_width=True,
                key=f"blk_{chosen['id']}",
            ):
                blocker.manual_block(
                    chosen["source_ip"],
                    reason=f"Manual SOC block (Alert #{chosen['id']}: {chosen['attack_type']})",
                )
                update_alert_action(chosen["id"], "MANUAL_BLOCKED", status="BLOCKED")
                st.success(f"Blocked {chosen['source_ip']}")
                st.rerun()
            if b2.button(
                "Unblock IP", use_container_width=True, key=f"ublk_{chosen['id']}"
            ):
                blocker.unblock(chosen["source_ip"])
                update_alert_action(chosen["id"], "UNBLOCKED", status="RESOLVED")
                st.info(f"Unblocked {chosen['source_ip']}")
                st.rerun()

        with right:
            st.markdown("**Plain-English XAI Narrative**")
            st.info(chosen["xai_narrative"])

            shap_dict = _safe_json_load(chosen.get("shap_json"))
            if shap_dict:
                items = sorted(
                    shap_dict.items(), key=lambda x: abs(x[1]), reverse=True
                )[:10][::-1]
                fig_shap = go.Figure(
                    go.Bar(
                        x=[v for _, v in items],
                        y=[k for k, _ in items],
                        orientation="h",
                        marker_color=[
                            "#DC2626" if v >= 0 else "#2563EB" for _, v in items
                        ],
                    )
                )
                fig_shap.update_layout(
                    title="Auto SHAP Local Contribution (Top 10)",
                    height=300,
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_shap, use_container_width=True)

                if st.button("Compare with LIME (On-Demand)", key=f"lime_{chosen['id']}"):
                    with st.spinner("Computing LIME explanation for this alert..."):
                        try:
                            ai_eng, xai_exp = load_xai_tools()
                            feats = _safe_json_load(chosen.get("features_json"))
                            f_df = ai_eng.prepare_dataframe(feats)
                            cls_idx = (
                                ai_eng.class_names.index(chosen["attack_type"])
                                if chosen["attack_type"] in ai_eng.class_names
                                else None
                            )
                            lime_res = xai_exp.explain_lime(
                                f_df, class_idx=cls_idx, num_features=10, num_samples=1000
                            )
                            l_items = lime_res["top_features"][::-1]
                            fig_lime = go.Figure(
                                go.Bar(
                                    x=[x["contribution"] for x in l_items],
                                    y=[x["rule"] for x in l_items],
                                    orientation="h",
                                    marker_color=[
                                        "#DC2626" if x["contribution"] >= 0 else "#2563EB"
                                        for x in l_items
                                    ],
                                )
                            )
                            fig_lime.update_layout(
                                title=f"LIME Local Explanation ({lime_res['latency_ms']:.0f} ms)",
                                height=300,
                                margin=dict(l=10, r=10, t=35, b=10),
                            )
                            st.plotly_chart(fig_lime, use_container_width=True)
                        except Exception as e:
                            st.error(f"LIME error: {e}")
            else:
                st.caption("Rule/Signature/Malware alert — no tabular SHAP vector.")

with tab_hitl:
    st.subheader("Tier 2 (70%-94%) Human-in-the-Loop Queue")
    pending = [a for a in alerts if a["action_taken"] == "PENDING_HITL"]
    if not pending:
        st.success("No alerts waiting for analyst approval.")
    else:
        for a in pending:
            with st.container(border=True):
                col_a, col_b, col_c = st.columns([3.5, 1.0, 1.0])
                col_a.markdown(
                    f"**Alert #{a['id']}** — `{a['attack_type']}` ({a['confidence']*100:.1f}%) from "
                    f"`{a['source_ip']}` ({a['city']}, {a['country']}) | {a['browser_tool']}\n\n"
                    f"_{a['xai_narrative']}_"
                )
                if col_b.button(
                    "Approve Block",
                    type="primary",
                    key=f"hitl_blk_{a['id']}",
                    use_container_width=True,
                ):
                    blocker.manual_block(
                        a["source_ip"],
                        reason=f"HitL Approved Alert #{a['id']}",
                        blocked_by="HITL_ANALYST",
                    )
                    update_alert_action(a["id"], "HITL_BLOCKED", status="BLOCKED")
                    st.rerun()
                if col_c.button(
                    "Dismiss", key=f"hitl_dis_{a['id']}", use_container_width=True
                ):
                    update_alert_action(a["id"], "HITL_DISMISSED", status="RESOLVED")
                    st.rerun()

with tab_blocks:
    st.subheader("Active Blocked IPs")
    if not blocked:
        st.write("No active blocked IPs.")
    else:
        st.dataframe(pd.DataFrame(blocked), use_container_width=True, hide_index=True)
        target_ip = st.selectbox("Select IP to unblock", [r["ip"] for r in blocked])
        if st.button("Unblock Selected IP"):
            blocker.unblock(target_ip)
            st.success(f"Unblocked {target_ip}")
            st.rerun()

    st.divider()
    with st.form("manual_block_form"):
        st.markdown("**Manual Block IP**")
        new_ip = st.text_input("IP Address", placeholder="203.0.113.50")
        reason = st.text_input("Reason", value="Manual analyst block")
        if st.form_submit_button("Add to Blocklist") and new_ip.strip():
            blocker.manual_block(
                new_ip.strip(), reason=reason.strip(), blocked_by="ANALYST"
            )
            st.success(f"Blocked {new_ip.strip()}")
            st.rerun()

if auto_refresh:
    time.sleep(3)
    st.rerun()
