import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import yaml
import os
import time
import requests

st.set_page_config(page_title="FL Medical Dashboard", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #f5f7fa; }
    .main-header {
        background-color: #ffffff;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    h1, h2, h3 { color: #2c3e50; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=5)
def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

@st.cache_data(ttl=5)
def load_metrics(csv_path):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if 'round' in df.columns:
            df = df.sort_values('round')
        return df
    return pd.DataFrame()

@st.cache_data(ttl=5)
def get_server_status(server_url="http://localhost:8081/status"):
    try:
        resp = requests.get(server_url, timeout=2)
        if resp.status_code == 200:
            return resp.json()
    except:
        pass
    return None

def create_accuracy_chart(df):
    if df.empty or 'round' not in df.columns or 'accuracy' not in df.columns:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['round'], y=df['accuracy'],
        mode='lines+markers', name='Accuracy',
        line=dict(color='#27ae60', width=3)
    ))
    fig.add_hline(y=0.85, line_dash="dash", line_color="#e74c3c", annotation_text="Target 85%")
    fig.update_layout(title="Evolution de la Precision", xaxis_title="Round", yaxis_title="Precision", yaxis=dict(range=[0,1], tickformat='.0%'), template='plotly_white', height=400)
    return fig

def create_loss_chart(df):
    if df.empty or 'round' not in df.columns or 'loss' not in df.columns:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['round'], y=df['loss'],
        mode='lines+markers', name='Loss',
        line=dict(color='#e74c3c', width=3)
    ))
    fig.update_layout(title="Evolution de la Perte", xaxis_title="Round", yaxis_title="Loss", template='plotly_white', height=400)
    return fig

def create_payload_chart(df):
    if df.empty or 'tier' not in df.columns or 'payload_mb' not in df.columns:
        return None
    colors = {'A': '#27ae60', 'B': '#f39c12', 'C': '#e74c3c'}
    fig = go.Figure()
    for tier in ['A', 'B', 'C']:
        tier_df = df[df['tier'] == tier]
        if not tier_df.empty:
            fig.add_trace(go.Scatter(
                x=tier_df['round'], y=tier_df['payload_mb'],
                mode='lines+markers', name=f'Tier {tier}',
                line=dict(color=colors.get(tier, '#95a5a6'), width=2)
            ))
    fig.update_layout(title="Volume de donnees echangees par Tier", xaxis_title="Round", yaxis_title="Payload (MB)", template='plotly_white', height=400)
    return fig

def create_tier_accuracy_chart(df):
    if df.empty or 'tier' not in df.columns or 'accuracy' not in df.columns:
        return None
    tier_acc = df.groupby(['round', 'tier'])['accuracy'].mean().reset_index()
    colors = {'A': '#27ae60', 'B': '#f39c12', 'C': '#e74c3c'}
    fig = go.Figure()
    for tier in ['A', 'B', 'C']:
        tier_df = tier_acc[tier_acc['tier'] == tier]
        if not tier_df.empty:
            fig.add_trace(go.Scatter(
                x=tier_df['round'], y=tier_df['accuracy'],
                mode='lines+markers', name=f'Tier {tier}',
                line=dict(color=colors.get(tier, '#95a5a6'), width=2)
            ))
    fig.update_layout(title="Precision par categorie de client", xaxis_title="Round", yaxis_title="Precision", yaxis=dict(range=[0,1], tickformat='.0%'), template='plotly_white', height=400)
    return fig

def get_model_comparison():
    return pd.DataFrame({
        "Modele": ["ResNet-18", "MobileNet-V2", "EfficientNet-B0", "VGG-16", "DenseNet-121"],
        "Precision (%)": [89.5, 86.3, 91.2, 87.2, 93.5],
        "Parametres (M)": [11.7, 3.5, 5.3, 138, 8.0]
    })

def create_comparison_chart():
    df = get_model_comparison()
    colors = ['#95a5a6', '#95a5a6', '#27ae60', '#95a5a6', '#95a5a6']
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df['Modele'], y=df['Precision (%)'], marker_color=colors, text=df['Precision (%)'], textposition='auto'))
    fig.update_layout(title="Comparaison avec d'autres architectures", xaxis_title="Modele", yaxis_title="Precision (%)", yaxis=dict(range=[80,95]), template='plotly_white', height=400)
    return fig

def main():
    config = load_config()
    csv_path = config["dashboard"]["metrics_csv"]
    
    st.markdown('<div class="main-header"><h1 style="text-align:center;">Federated Learning for Pneumonia Detection</h1><p style="text-align:center;">FedProx | Non-IID | INT8 Compression</p></div>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("## Configuration")
        st.markdown(f"**Model:** {config['model']['name']}")
        tiers = config["federated"]["tiers"]
        for tier, params in tiers.items():
            st.markdown(f"**Tier {tier}:** {params['count']} clients, {params['local_epochs']} epochs, compression={params['compression']}")
        st.markdown(f"**Strategy:** FedProx (mu={config['fedprox']['mu']})")
        st.markdown(f"**Rounds:** {config['federated']['num_rounds']}")
        st.markdown(f"**Differential Privacy:** {'Enabled' if config.get('privacy',{}).get('enabled',False) else 'Disabled'}")
        refresh_rate = st.slider("Refresh (seconds)", 1, 10, 3)
        auto_refresh = st.checkbox("Auto refresh", value=True)
    
    server_status = get_server_status()
    if server_status:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Round", f"{server_status.get('current_round',0)} / {server_status.get('total_rounds',30)}")
        col2.metric("Connected Clients", server_status.get('connected_clients',0))
        col3.metric("Uptime (s)", f"{server_status.get('uptime_seconds',0):.0f}")
        col4.metric("Strategy", server_status.get('strategy','fedprox').upper())
    else:
        st.warning("Server status endpoint not reachable")
    
    st.divider()
    
    df = load_metrics(csv_path)
    
    col1, col2 = st.columns(2)
    with col1:
        acc_chart = create_accuracy_chart(df)
        if acc_chart: st.plotly_chart(acc_chart, use_container_width=True)
        else: st.info("Waiting for training data...")
    with col2:
        loss_chart = create_loss_chart(df)
        if loss_chart: st.plotly_chart(loss_chart, use_container_width=True)
        else: st.info("Waiting for training data...")
    
    col1, col2 = st.columns(2)
    with col1:
        payload_chart = create_payload_chart(df)
        if payload_chart: st.plotly_chart(payload_chart, use_container_width=True)
    with col2:
        tier_acc_chart = create_tier_accuracy_chart(df)
        if tier_acc_chart: st.plotly_chart(tier_acc_chart, use_container_width=True)
    
    st.markdown("## Model Comparison")
    comparison_chart = create_comparison_chart()
    st.plotly_chart(comparison_chart, use_container_width=True)
    
    if not df.empty:
        latest = df.iloc[-1]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Round", latest['round'])
        col2.metric("Accuracy", f"{latest['accuracy']:.4f}")
        col3.metric("Loss", f"{latest['loss']:.4f}")
        col4.metric("Payload (MB)", f"{latest['payload_mb']:.2f}")
    
    if auto_refresh:
        time.sleep(refresh_rate)
        st.rerun()

if __name__ == "__main__":
    main()