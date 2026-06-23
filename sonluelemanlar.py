import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Sayfa Ayarları
st.set_page_config(page_title="2D Kafes Sistem Analizörü V2", layout="wide")
st.title("Sonlu Elemanlar Yöntemi (FEM) ile 2D Kafes Sistem Analizörü")
st.markdown("Kafes sisteminizin düğüm noktalarını, çubuklarını, mesnetlerini ve yüklerini girerek anlık yapısal analiz gerçekleştirebilirsiniz.")
st.markdown("---")

# SOL PANEL: MALZEME VE EMNİYET GİRİŞLERİ
st.sidebar.header("Malzeme ve Kesit Özellikleri")

material_options = {
    "Yapısal Çelik S235 (Akma: 235 MPa)": {"E_gpa": 210.0, "yield_mpa": 235.0},
    "Yapısal Çelik S355 (Akma: 355 MPa)": {"E_gpa": 210.0, "yield_mpa": 355.0},
    "Alüminyum 6061-T6 (Akma: 240 MPa)": {"E_gpa": 70.0, "yield_mpa": 240.0},
    "Özel Malzeme (Elle Gir)": {"E_gpa": 200.0, "yield_mpa": 250.0}
}

mat_selection = st.sidebar.selectbox("Malzeme Tipi:", list(material_options.keys()))

if mat_selection == "Özel Malzeme (Elle Gir)":
    E_gpa = st.sidebar.number_input("Elastisite Modülü (E - GPa)", value=200.0, min_value=1.0, step=10.0)
    yield_mpa = st.sidebar.number_input("Akma Dayanımı (σ_akma - MPa)", value=250.0, min_value=1.0, step=10.0)
else:
    E_gpa = material_options[mat_selection]["E_gpa"]
    yield_mpa = material_options[mat_selection]["yield_mpa"]
    st.sidebar.info(f"Seçilen: E = {E_gpa} GPa, Akma = {yield_mpa} MPa")

A_cm2 = st.sidebar.number_input("Kesit Alanı (A - cm²)", value=10.0, min_value=0.1, step=1.0)

E = E_gpa * 1e9
A = A_cm2 * 1e-4

# ADIM 1: VERİ GİRİŞ TABLOLARI
col_tbl1, col_tbl2 = st.columns(2)

with col_tbl1:
    st.subheader("1. Düğüm Noktaları (Nodes) & Mesnetler")
    st.caption("Mesnet tipleri: Serbest, Sabit, Hareketli (X), Hareketli (Y)")
    
    default_nodes = pd.DataFrame([
        {"Düğüm No": 1, "X (m)": 0.0, "Y (m)": 0.0, "Mesnet Tipi": "Sabit"},
        {"Düğüm No": 2, "X (m)": 4.0, "Y (m)": 0.0, "Mesnet Tipi": "Hareketli (X)"},
        {"Düğüm No": 3, "X (m)": 2.0, "Y (m)": 3.0, "Mesnet Tipi": "Serbest"}
    ])
    
    node_df = st.data_editor(
        default_nodes, 
        num_rows="dynamic", 
        key="node_editor",
        column_config={
            "Mesnet Tipi": st.column_config.SelectboxColumn(
                options=["Serbest", "Sabit", "Hareketli (X)", "Hareketli (Y)"],
                required=True
            )
        },
        use_container_width=True
    )

with col_tbl2:
    st.subheader("2. Çubuklar (Elements) & Yükler (Forces)")
    st.caption("Düğümlere binen tekil yükleri (kN) girin.")
    
    default_elements = pd.DataFrame([
        {"Çubuk No": 1, "Düğüm A": 1, "Düğüm B": 2, "Fx (kN)": 0.0, "Fy (kN)": 0.0},
        {"Çubuk No": 2, "Düğüm A": 2, "Düğüm B": 3, "Fx (kN)": 0.0, "Fy (kN)": 0.0},
        {"Çubuk No": 3, "Düğüm A": 3, "Düğüm B": 1, "Fx (kN)": 50.0, "Fy (kN)": -100.0}
    ])
    
    elem_df = st.data_editor(default_elements, num_rows="dynamic", key="elem_editor", use_container_width=True)

# ADIM 2: ARKA PLANDA ÇÖZÜM MOTORU (FEM ENGINE)
if st.button("SİSTEMI ANALİZ ET VE GÖRSELLEŞTİR", type="primary", use_container_width=True):
    try:
        nodes = {}
        boundary_conditions = {}
        forces = {}
        raw_mesnet_dict = {}
        
        for _, row in node_df.dropna(subset=["Düğüm No"]).iterrows():
            n_id = int(row["Düğüm No"])
            nodes[n_id] = (float(row["X (m)"]), float(row["Y (m)"]))
            m_tip = row["Mesnet Tipi"]
            raw_mesnet_dict[n_id] = m_tip
            
            if m_tip == "Sabit":
                boundary_conditions[n_id] = [False, False]
            elif m_tip == "Hareketli (X)":
                boundary_conditions[n_id] = [True, False]
            elif m_tip == "Hareketli (Y)":
                boundary_conditions[n_id] = [False, True]
            else:
                boundary_conditions[n_id] = [True, True]
                
            forces[n_id] = [0.0, 0.0]

        elements = []
        for _, row in elem_df.dropna(subset=["Çubuk No"]).iterrows():
            elements.append((int(row["Düğüm A"]), int(row["Düğüm B"])))
            dA = int(row["Düğüm A"])
            dB = int(row["Düğüm B"])
            forces[dA][0] += float(row["Fx (kN)"]) * 1000
            forces[dA][1] += float(row["Fy (kN)"]) * 1000
            forces[dB][0] += float(row["Fx (kN)"]) * 1000
            forces[dB][1] += float(row["Fy (kN)"]) * 1000

        num_nodes = len(nodes)
        num_dof = 2 * num_nodes
        
        K_global = np.zeros((num_dof, num_dof))
        F_global = np.zeros(num_dof)
        node_indices = {node_id: idx for idx, node_id in enumerate(sorted(nodes.keys()))}
        
        for n_id, force_vals in forces.items():
            idx = node_indices[n_id]
            F_global[2*idx] = force_vals[0]
            F_global[2*idx+1] = force_vals[1]
            
        element_info = []
        for nA, nB in elements:
            idxA = node_indices[nA]
            idxB = node_indices[nB]
            x1, y1 = nodes[nA]
            x2, y2 = nodes[nB]
            
            L = np.hypot(x2 - x1, y2 - y1)
            c = (x2 - x1) / L
            s = (y2 - y1) / L
            
            k_local = (A * E / L) * np.array([
                [c**2, c*s, -c**2, -c*s],
                [c*s, s**2, -c*s, -s**2],
                [-c**2, -c*s, c**2, c*s],
                [-c*s, -s**2, c*s, s**2]
            ])
            
            dofs = [2*idxA, 2*idxA+1, 2*idxB, 2*idxB+1]
            for i in range(4):
                for j in range(4):
                    K_global[dofs[i], dofs[j]] += k_local[i, j]
                    
            element_info.append({"nodes": (nA, nB), "L": L, "c": c, "s": s, "dofs": dofs})

        active_dofs = []
        for n_id in sorted(nodes.keys()):
            idx = node_indices[n_id]
            if boundary_conditions[n_id][0]: active_dofs.append(2*idx)
            if boundary_conditions[n_id][1]: active_dofs.append(2*idx+1)
            
        K_reduced = K_global[np.ix_(active_dofs, active_dofs)]
        F_reduced = F_global[active_dofs]
        
        U_reduced = np.linalg.solve(K_reduced, F_reduced)
        
        U_global = np.zeros(num_dof)
        for i, dof in enumerate(active_dofs):
            U_global[dof] = U_reduced[i]
            
        # ÇUBUK GERİLMELERİ VE EMNİYET FAKTÖRÜ HESABI
        bar_results = []
        for elem in element_info:
            u_elem = U_global[elem["dofs"]]
            delta = (u_elem[2] - u_elem[0]) * elem["c"] + (u_elem[3] - u_elem[1]) * elem["s"]
            force = (A * E / elem["L"]) * delta
            stress = force / A / 1e6 # MPa
            
            abs_stress = abs(stress)
            if abs_stress > 0.01:
                fos = yield_mpa / abs_stress
                fos_str = f"{fos:.2f}" if fos < 100 else "Güvenli (>100)"
            else:
                fos = 999.0
                fos_str = "Sonsuz (Yüksüz)"
                
            if abs_stress > yield_mpa:
                status = "HASAR (Kritik Gerilme!)"
            else:
                status = "Çekme (Tension)" if stress > 0.01 else ("Basma (Compression)" if stress < -0.01 else "Sıfır Elemanı")
                
            bar_results.append({
                "Çubuk": f"{elem['nodes'][0]} - {elem['nodes'][1]}",
                "Kuvvet (kN)": round(force / 1000, 2),
                "Gerilme (MPa)": round(stress, 2),
                "Emniyet Faktörü (FoS)": fos_str,
                "Durum / Mod": status
            })

        # ADIM 3: GÖRSELLEŞTİRME VE SEMBOLLER (PLOTLY)
        st.markdown("---")
        st.success("Analiz Başarıyla Tamamlandı!")
        
        fig = go.Figure()
        scale_factor = 100 
        annotations = []
        
        # Çubuk Çizimleri
        for i, elem in enumerate(element_info):
            nA, nB = elem["nodes"]
            x1, y1 = nodes[nA]
            x2, y2 = nodes[nB]
            idxA = node_indices[nA]
            idxB = node_indices[nB]
            
            x1_d = x1 + U_global[2*idxA] * scale_factor
            y1_d = y1 + U_global[2*idxA+1] * scale_factor
            x2_d = x2 + U_global[2*idxB] * scale_factor
            y2_d = y2 + U_global[2*idxB+1] * scale_factor
            
            # Çubuğun orta noktası (Hitbox çözümü için kullanılacak)
            mid_x = (x1_d + x2_d) / 2
            mid_y = (y1_d + y2_d) / 2
            
            stress_val = bar_results[i]["Gerilme (MPa)"]
            
            if abs(stress_val) > yield_mpa:
                color = "#FF00FF" 
            else:
                color = "#FF4B4B" if stress_val < -0.1 else ("#1F77B4" if stress_val > 0.1 else "#7F7F7F")
            
            # Orijinal Yapı (Kesikli)
            fig.add_trace(go.Scatter(
                x=[x1, x2], y=[y1, y2], mode="lines",
                line=dict(color="#D3D3D3", width=1.5, dash="dash"),
                hoverinfo="none", showlegend=True if i==0 else False, name="Orijinal Durum"
            ))
            
            # Deforme Olmuş Yapı (Renkli Çubuk)
            fig.add_trace(go.Scatter(
                x=[x1_d, x2_d], y=[y1_d, y2_d], mode="lines",
                line=dict(color=color, width=4.5),
                hoverinfo="none", showlegend=False
            ))
            
            # KESİN HİTBOX ÇÖZÜMÜ: Çubuğun tam ortasına yerleştirilen görünmez veri tetikleyici nokta
            fig.add_trace(go.Scatter(
                x=[mid_x], y=[mid_y], mode="markers",
                marker=dict(size=14, color="rgba(0,0,0,0)"), # Görünmez büyük dairesel alan
                hovertext=f"Çubuk: {nA}-{nB}<br>Gerilme: {stress_val} MPa<br>Kuvvet: {bar_results[i]['Kuvvet (kN)']} kN<br>FoS: {bar_results[i]['Emniyet Faktörü (FoS)']}",
                hoverinfo="text", showlegend=False
            ))

            # ÇUBUK İÇ KUVVET OKLARI (ÇEKME / BASMA YÖNLERİ)
            if abs(stress_val) > 0.1:
                # Birim vektör hesabı
                dx = x2_d - x1_d
                dy = y2_d - y1_d
                dist = np.hypot(dx, dy)
                ux = dx / dist
                uy = dy / dist
                
                # Okların çubuğun ortasından biraz uzaklaşması için konum ayarı
                offset = 0.25 
                
                if stress_val > 0: # ÇEKME (Tension): Düğümlerden dışarı, çubuğun ortasına doğru oklar
                    # 1. Düğümden ortaya bakan ok
                    annotations.append(dict(
                        x=mid_x - ux*offset, y=mid_y - uy*offset, ax=x1_d + ux*offset, ay=y1_d + uy*offset,
                        xref='x', yref='y', axref='x', ayref='y', text='', showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor='#1F77B4'
                    ))
                    # 2. Düğümden ortaya bakan ok
                    annotations.append(dict(
                        x=mid_x + ux*offset, y=mid_y + uy*offset, ax=x2_d - ux*offset, ay=y2_d - uy*offset,
                        xref='x', yref='y', axref='x', ayref='y', text='', showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor='#1F77B4'
                    ))
                else: # BASMA (Compression): Ortadan dışarı, düğümlere doğru basan oklar
                    # 1. Düğüme doğru basan ok
                    annotations.append(dict(
                        x=x1_d + ux*offset, y=y1_d + uy*offset, ax=mid_x - ux*offset, ay=mid_y - uy*offset,
                        xref='x', yref='y', axref='x', ayref='y', text='', showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor='#FF4B4B'
                    ))
                    # 2. Düğüme doğru basan ok
                    annotations.append(dict(
                        x=x2_d - ux*offset, y=y2_d - uy*offset, ax=mid_x + ux*offset, ay=mid_y + uy*offset,
                        xref='x', yref='y', axref='x', ayref='y', text='', showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor='#FF4B4B'
                    ))

        # MESNET SEMBOLLERİNİN GRAFİĞE EKLENMESİ
        for n_id, (xn, yn) in nodes.items():
            m_tip = raw_mesnet_dict[n_id]
            if m_tip == "Sabit":
                fig.add_trace(go.Scatter(
                    x=[xn], y=[yn - 0.15], mode="markers",
                    marker=dict(symbol="triangle-up", size=18, color="#FF9900", line=dict(color="black", width=1)),
                    hovertext="Sabit Mesnet (X & Y Kısıtlı)", hoverinfo="text", showlegend=False
                ))
            elif m_tip == "Hareketli (X)":
                fig.add_trace(go.Scatter(
                    x=[xn], y=[yn - 0.15], mode="markers",
                    marker=dict(symbol="circle", size=12, color="#00CC66", line=dict(color="black", width=1)),
                    hovertext="Hareketli Mesnet (Y Kısıtlı, X Serbest)", hoverinfo="text", showlegend=False
                ))
            elif m_tip == "Hareketli (Y)":
                fig.add_trace(go.Scatter(
                    x=[xn - 0.15], y=[yn], mode="markers",
                    marker=dict(symbol="circle", size=12, color="#00CC66", line=dict(color="black", width=1)),
                    hovertext="Hareketli Mesnet (X Kısıtlı, Y Serbest)", hoverinfo="text", showlegend=False
                ))

        # DIŞ YÜK OKLARININ GRAFİĞE EKLENMESİ
        for n_id, (xn, yn) in nodes.items():
            fx_n = forces[n_id][0]
            fy_n = forces[n_id][1]
            
            if abs(fx_n) > 0.1 or abs(fy_n) > 0.1:
                ax = xn - (fx_n / 100000) if abs(fx_n) > 0 else xn
                ay = yn - (fy_n / 100000) if abs(fx_n) > 0 else yn + 0.5 if fy_n < 0 else yn - 0.5
                
                annotations.append(dict(
                    x=xn, y=yn, ax=ax, ay=ay,
                    xref='x', yref='y', axref='x', ayref='y',
                    text='', showarrow=True, arrowhead=3, arrowsize=1.5, arrowwidth=3, arrowcolor='#CC0000'
                ))

        # Düğüm Noktaları
        x_nodes = [n[0] for n in nodes.values()]
        y_nodes = [n[1] for n in nodes.values()]
        node_labels = [f"Düğüm {k}" for k in nodes.keys()]
        
        fig.add_trace(go.Scatter(
            x=x_nodes, y=y_nodes, mode="markers+text",
            marker=dict(color="#2E3B4E", size=12, line=dict(color="white", width=2)),
            text=node_labels, textposition="top center", name="Düğüm Noktaları"
        ))
        
        fig.update_layout(
            title="Kafes Şeması (Turuncu: Sabit, Yeşil: Hareketli Mesnet, Kırmızı Kalın Ok: Dış Yük)",
            xaxis=dict(title="X Koordinatı (m)", scaleratio=1, scaleanchor="y"),
            yaxis=dict(title="Y Koordinatı (m)"),
            height=600, showlegend=True, template="plotly_white",
            annotations=annotations,
            hovermode="closest"
        )
        
        # Çıktı Ekranı Layoutu
        col_res1, col_res2 = st.columns([4, 3])
        
        with col_res1:
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Deformasyon ölçeği görsel takip için grafikte x100 abartılmıştır. Çubukların tam ortasına gelerek verileri inceleyebilirsiniz.")
            
        with col_res2:
            st.markdown(f"### Yapısal Güvenlik ve Analiz Raporu")
            st.markdown(f"Seçilen Malzeme Sınırı: {yield_mpa} MPa (Akma)")
            st.dataframe(pd.DataFrame(bar_results), use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Analiz Başarısız. Geometrik kararsızlık veya girdi hatası mevcut. Detay: {e}")