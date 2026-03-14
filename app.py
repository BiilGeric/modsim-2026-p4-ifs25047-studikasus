import numpy as np
from scipy.integrate import solve_ivp
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math

# ====================
# 1. KONFIGURASI & SETUP
# ====================

@dataclass
class TankConfig:
    """Konfigurasi parameter sistem tangki air"""
    # Dimensi tangki
    tank_diameter: float = 2.0          # meter
    tank_height: float = 3.0            # meter
    
    # Parameter inlet (pengisian)
    inlet_flow_rate: float = 50.0       # liter/menit
    inlet_pressure: float = 200.0       # kPa
    
    # Parameter outlet (pengosongan)
    outlet_diameter: float = 0.05       # meter
    outlet_height: float = 0.1          # meter dari bawah tangki
    
    # Parameter sistem
    gravity: float = 9.81               # m/s²
    water_density: float = 1000.0       # kg/m³
    
    # Kondisi awal
    initial_water_level: float = 0.0    # meter
    target_water_level: float = 2.5     # meter
    
    # Parameter simulasi
    simulation_time: float = 120.0      # menit
    time_step: float = 0.5              # detik
    
    # Atribut yang dihitung
    tank_radius: float = field(init=False, default=None)
    tank_cross_section: float = field(init=False, default=None)
    tank_volume: float = field(init=False, default=None)
    max_inlet_height: float = field(init=False, default=None)
    
    def __post_init__(self):
        """Validasi konfigurasi dan hitung atribut turunan"""
        self.tank_radius = self.tank_diameter / 2
        self.tank_cross_section = math.pi * self.tank_radius ** 2
        self.tank_volume = self.tank_cross_section * self.tank_height
        self.max_inlet_height = self.tank_height * 0.95  # Safety margin
        
        # Validasi
        if self.initial_water_level < 0 or self.initial_water_level > self.tank_height:
            st.warning(f"⚠️ Tingkat air awal tidak valid")
        if self.target_water_level > self.tank_height:
            st.warning(f"⚠️ Target tingkat air melebihi tinggi tangki")
    
    def copy(self):
        """Buat salinan konfigurasi"""
        params = {k: v for k, v in self.__dict__.items() 
                 if k not in ['tank_radius', 'tank_cross_section', 'tank_volume', 'max_inlet_height']}
        new_config = TankConfig(**params)
        return new_config
    
    def update_parameter(self, parameter_name: str, value: float):
        """Update satu parameter dan hitung ulang atribut turunan"""
        if parameter_name in self.__annotations__:
            setattr(self, parameter_name, value)
            self.__post_init__()
        else:
            raise ValueError(f"Parameter {parameter_name} tidak valid")

# ====================
# 2. MODEL FISIKA TANGKI AIR
# ====================

class TankPhysicsModel:
    """Model fisika untuk sistem tangki air"""
    
    def __init__(self, config: TankConfig):
        self.config = config
    
    def inlet_flow_rate_m3_per_s(self) -> float:
        """Konversi inlet flow rate dari liter/menit ke m³/s"""
        return self.config.inlet_flow_rate / 60000.0
    
    def outlet_flow_rate(self, water_level: float) -> float:
        """
        Hitung outlet flow rate menggunakan Torricelli's Law
        Q = Cd * A * sqrt(2 * g * h)
        
        Dimana:
        - Cd = discharge coefficient (~0.6)
        - A = outlet area (m²)
        - g = gravity (m/s²)
        - h = water height above outlet (m)
        """
        if water_level <= self.config.outlet_height:
            return 0.0
        
        Cd = 0.6  # Discharge coefficient
        outlet_area = math.pi * (self.config.outlet_diameter / 2) ** 2
        h = water_level - self.config.outlet_height
        
        flow_rate = Cd * outlet_area * math.sqrt(2 * self.config.gravity * h)
        return flow_rate  # m³/s
    
    def inlet_control(self, water_level: float, target_level: float, 
                      inlet_active: bool) -> float:
        """
        Kontrol inlet berdasarkan level air
        Inlet berhenti saat mencapai target level
        """
        if not inlet_active:
            return 0.0
        
        if water_level >= target_level:
            return 0.0  # Tutup inlet
        
        return self.inlet_flow_rate_m3_per_s()
    
    def calculate_filling_time(self, initial_level: float = 0.0, 
                              target_level: float = None) -> Optional[float]:
        """
        Hitung waktu pengisian tangki dari level tertentu ke target level
        Asumsi: inlet aktif, outlet tertutup
        """
        if target_level is None:
            target_level = self.config.target_water_level
        
        if target_level <= initial_level:
            return 0.0
        
        volume_needed = self.config.tank_cross_section * (target_level - initial_level)
        flow_rate = self.inlet_flow_rate_m3_per_s()
        
        if flow_rate <= 0:
            return None
        
        time_seconds = volume_needed / flow_rate
        return time_seconds / 60.0  # Convert to minutes
    
    def calculate_emptying_time(self, initial_level: float = None,
                               final_level: float = 0.0) -> Optional[float]:
        """
        Hitung waktu pengosongan tangki dari level awal ke level akhir
        Menggunakan numerical integration karena outlet flow non-linear
        """
        if initial_level is None:
            initial_level = self.config.target_water_level
        
        # Gunakan simulasi untuk menghitung
        return None  # Akan dihitung melalui ODE solver

# ====================
# 3. SISTEM PERSAMAAN DIFERENSIAL
# ====================

class TankDifferentialEquations:
    """Sistem persamaan diferensial untuk simulasi tangki air"""
    
    def __init__(self, physics_model: TankPhysicsModel, 
                 inlet_active: bool = True, outlet_active: bool = True):
        self.physics = physics_model
        self.config = physics_model.config
        self.inlet_active = inlet_active
        self.outlet_active = outlet_active
    
    def system_equations(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Sistem persamaan diferensial:
        y = [water_level]
        
        dh/dt = (Q_in - Q_out) / A
        
        Dimana:
        - h = water level (m)
        - Q_in = inlet flow rate (m³/s)
        - Q_out = outlet flow rate (m³/s)
        - A = tank cross-section area (m²)
        """
        water_level = y[0]
        
        # Kontrol inlet berdasarkan level
        Q_in = self.physics.inlet_control(water_level, 
                                         self.config.target_water_level,
                                         self.inlet_active)
        
        # Outlet flow (only if outlet is active and water level > outlet height)
        Q_out = 0.0
        if self.outlet_active and water_level > self.config.outlet_height:
            Q_out = self.physics.outlet_flow_rate(water_level)
        
        # Rate of change of water level
        dh_dt = (Q_in - Q_out) / self.config.tank_cross_section
        
        return np.array([dh_dt])
    
    def get_initial_conditions(self) -> np.ndarray:
        """Kondisi awal sistem"""
        return np.array([self.config.initial_water_level])
    
    def set_inlet_state(self, active: bool):
        """Set state inlet"""
        self.inlet_active = active
    
    def set_outlet_state(self, active: bool):
        """Set state outlet"""
        self.outlet_active = active

# ====================
# 4. SIMULATOR UTAMA
# ====================

class WaterTankSimulator:
    """Simulator utama untuk sistem tangki air"""
    
    def __init__(self, config: TankConfig, inlet_active: bool = True, 
                 outlet_active: bool = True):
        self.config = config
        self.physics = TankPhysicsModel(config)
        self.equations = TankDifferentialEquations(self.physics, inlet_active, outlet_active)
        
        # Results storage
        self.time_history = None
        self.level_history = None
        self.volume_history = None
        self.inlet_flow_history = None
        self.outlet_flow_history = None
        self.results = None
    
    def run_simulation(self) -> Dict:
        """Jalankan simulasi"""
        
        # Setup time
        t_span = (0, self.config.simulation_time * 60)  # Convert to seconds
        t_eval = np.arange(0, self.config.simulation_time * 60, 
                          self.config.time_step)
        
        # Initial conditions
        y0 = self.equations.get_initial_conditions()
        
        # Solve ODE system
        solution = solve_ivp(
            fun=self.equations.system_equations,
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6,
            atol=1e-9,
            dense_output=True,
            events=self._create_events()
        )
        
        # Store results
        self.time_history = solution.t / 60.0  # Convert to minutes
        self.level_history = solution.y[0]
        self.volume_history = self.level_history * self.config.tank_cross_section * 1000  # Convert to liters
        
        # Calculate flow rates at each time step
        self._calculate_flow_histories()
        
        # Calculate metrics
        self.results = self._calculate_metrics()
        
        return self.results
    
    def _create_events(self):
        """Create event functions for detecting important states"""
        def target_reached(t, y):
            return y[0] - self.config.target_water_level
        target_reached.terminal = False
        target_reached.direction = 1
        
        def empty(t, y):
            return y[0] - 0.01  # Empty when level < 1 cm
        empty.terminal = False
        empty.direction = -1
        
        return [target_reached, empty]
    
    def _calculate_flow_histories(self):
        """Hitung historis flow rate"""
        self.inlet_flow_history = np.zeros_like(self.time_history)
        self.outlet_flow_history = np.zeros_like(self.time_history)
        
        for i, level in enumerate(self.level_history):
            # Inlet flow
            self.inlet_flow_history[i] = (
                self.physics.inlet_control(level, 
                                          self.config.target_water_level,
                                          self.equations.inlet_active) * 60000
            )  # Convert to liters/min
            
            # Outlet flow
            if self.equations.outlet_active and level > self.config.outlet_height:
                self.outlet_flow_history[i] = (
                    self.physics.outlet_flow_rate(level) * 60000
                )  # Convert to liters/min
    
    def _calculate_metrics(self) -> Dict:
        """Hitung metrik kinerja sistem"""
        if self.time_history is None:
            raise ValueError("Jalankan simulasi terlebih dahulu")
        
        metrics = {
            # Time metrics
            'time_to_target': self._get_time_to_level(self.config.target_water_level),
            'time_to_empty': self._get_time_to_level(0.01),
            'time_to_half': self._get_time_to_level(self.config.tank_height / 2),
            
            # Level metrics
            'max_level': np.max(self.level_history),
            'min_level': np.min(self.level_history),
            'final_level': self.level_history[-1],
            
            # Volume metrics
            'max_volume': np.max(self.volume_history),
            'final_volume': self.volume_history[-1],
            'total_volume': self.config.tank_volume * 1000,  # liters
            'fill_percentage': (self.level_history[-1] / self.config.tank_height) * 100,
            
            # Flow metrics
            'avg_inlet_flow': np.mean(self.inlet_flow_history),
            'avg_outlet_flow': np.mean(self.outlet_flow_history),
            'total_water_in': np.sum(self.inlet_flow_history) * (self.config.time_step / 60),  # liters
            'total_water_out': np.sum(self.outlet_flow_history) * (self.config.time_step / 60),  # liters
        }
        
        return metrics
    
    def _get_time_to_level(self, target_level: float) -> Optional[float]:
        """Waktu untuk mencapai level tertentu"""
        indices = np.where(self.level_history >= target_level)[0]
        if len(indices) > 0:
            return self.time_history[indices[0]]
        return None
    
    def estimate_filling_time(self) -> float:
        """Estimasi waktu pengisian dengan asumsi flow rate konstan"""
        return self.physics.calculate_filling_time(
            self.config.initial_water_level,
            self.config.target_water_level
        )

# ====================
# 5. VISUALISASI dengan PLOTLY
# ====================

class TankVisualization:
    """Kelas untuk visualisasi hasil simulasi tangki air"""
    
    @staticmethod
    def plot_water_level_profile(simulator: WaterTankSimulator):
        """Plot profil tingkat air terhadap waktu"""
        fig = go.Figure()
        
        time = simulator.time_history
        level = simulator.level_history
        config = simulator.config
        
        # Tambah garis level air
        fig.add_trace(go.Scatter(
            x=time,
            y=level,
            mode='lines',
            name='Tingkat Air',
            line=dict(color='blue', width=3),
            hovertemplate='Waktu: %{x:.1f} menit<br>Level: %{y:.2f} m<extra></extra>'
        ))
        
        # Tambah garis referensi
        fig.add_hline(y=config.target_water_level, line_dash="dash",
                     line_color="green", opacity=0.7,
                     annotation_text=f"Target ({config.target_water_level} m)")
        
        fig.add_hline(y=config.outlet_height, line_dash="dot",
                     line_color="red", opacity=0.6,
                     annotation_text=f"Outlet ({config.outlet_height} m)")
        
        fig.add_hline(y=0, line_dash="solid",
                     line_color="black", opacity=0.3)
        
        fig.add_hline(y=config.tank_height, line_dash="solid",
                     line_color="black", opacity=0.3,
                     annotation_text=f"Kapasitas ({config.tank_height} m)")
        
        # Update layout
        fig.update_layout(
            title=dict(
                text='Profil Tingkat Air dalam Tangki',
                font=dict(size=20, family="Arial, sans-serif", color="darkblue")
            ),
            xaxis_title="Waktu (menit)",
            yaxis_title="Tingkat Air (m)",
            hovermode="x unified",
            showlegend=True,
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def plot_flow_rates(simulator: WaterTankSimulator):
        """Plot laju aliran inlet dan outlet"""
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Laju Aliran Inlet dan Outlet',
                          'Volume Air dalam Tangki'),
            vertical_spacing=0.15,
            shared_xaxes=True
        )
        
        time = simulator.time_history
        
        # Plot 1: Flow rates
        fig.add_trace(go.Scatter(
            x=time,
            y=simulator.inlet_flow_history,
            mode='lines',
            name='Inlet Flow',
            line=dict(color='green', width=2),
            hovertemplate='Waktu: %{x:.1f} menit<br>Inlet: %{y:.1f} L/min<extra></extra>'
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=time,
            y=simulator.outlet_flow_history,
            mode='lines',
            name='Outlet Flow',
            line=dict(color='red', width=2),
            hovertemplate='Waktu: %{x:.1f} menit<br>Outlet: %{y:.1f} L/min<extra></extra>'
        ), row=1, col=1)
        
        # Plot 2: Volume
        fig.add_trace(go.Scatter(
            x=time,
            y=simulator.volume_history,
            mode='lines',
            name='Volume',
            line=dict(color='blue', width=2),
            hovertemplate='Waktu: %{x:.1f} menit<br>Volume: %{y:.1f} L<extra></extra>'
        ), row=2, col=1)
        
        # Add capacity line
        fig.add_hline(y=simulator.config.tank_volume * 1000, line_dash="dash",
                     line_color="gray", opacity=0.6,
                     annotation_text="Kapasitas", row=2, col=1)
        
        # Update layout
        fig.update_layout(
            height=700,
            showlegend=True,
            hovermode="x unified",
            template="plotly_white"
        )
        
        fig.update_yaxes(title_text="Laju Aliran (L/min)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (L)", row=2, col=1)
        fig.update_xaxes(title_text="Waktu (menit)", row=2, col=1)
        
        return fig
    
    @staticmethod
    def plot_tank_simulation(simulator: WaterTankSimulator):
        """Plot simulasi tangki secara visual"""
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Profil Tingkat Air', 'Distribusi Waktu'),
            specs=[[{"type": "bar"}, {"type": "pie"}]]
        )
        
        # Bar chart untuk tingkat air di berbagai waktu
        time_snapshots = [0, len(simulator.time_history)//4, 
                         len(simulator.time_history)//2, 
                         3*len(simulator.time_history)//4,
                         len(simulator.time_history)-1]
        
        snapshot_times = [simulator.time_history[i] for i in time_snapshots]
        snapshot_levels = [simulator.level_history[i] for i in time_snapshots]
        
        fig.add_trace(go.Bar(
            x=[f't={t:.1f}m' for t in snapshot_times],
            y=snapshot_levels,
            name='Tingkat Air',
            marker_color='lightblue',
            hovertemplate='%{x}<br>Level: %{y:.2f} m<extra></extra>'
        ), row=1, col=1)
        
        # Pie chart untuk distribusi fase
        filling_time = simulator.results['time_to_target']
        total_time = simulator.time_history[-1]
        
        phases = {
            'Pengisian': filling_time if filling_time else 0,
            'Lainnya': max(0, total_time - (filling_time if filling_time else 0))
        }
        
        fig.add_trace(go.Pie(
            labels=list(phases.keys()),
            values=list(phases.values()),
            name='Fase',
            hovertemplate='%{label}: %{value:.1f} menit (%{percent})<extra></extra>'
        ), row=1, col=2)
        
        fig.update_layout(
            height=500,
            showlegend=True,
            template="plotly_white"
        )
        
        fig.update_yaxes(title_text="Tingkat Air (m)", row=1, col=1)
        
        return fig
    
    @staticmethod
    def plot_comparison_scenarios(simulators: List[WaterTankSimulator],
                                 labels: List[str]):
        """Plot perbandingan beberapa skenario simulasi"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Perbandingan Tingkat Air',
                          'Perbandingan Volume',
                          'Perbandingan Laju Inlet',
                          'Perbandingan Laju Outlet'),
            vertical_spacing=0.12,
            horizontal_spacing=0.12
        )
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        for i, sim in enumerate(simulators):
            color = colors[i % len(colors)]
            
            # Plot 1: Water level
            fig.add_trace(go.Scatter(
                x=sim.time_history,
                y=sim.level_history,
                mode='lines',
                name=labels[i],
                line=dict(color=color, width=2),
                hovertemplate='Waktu: %{x:.1f}m<br>Level: %{y:.2f}m<extra>'+labels[i]+'</extra>'
            ), row=1, col=1)
            
            # Plot 2: Volume
            fig.add_trace(go.Scatter(
                x=sim.time_history,
                y=sim.volume_history,
                mode='lines',
                name=labels[i],
                line=dict(color=color, width=2),
                showlegend=False,
                hovertemplate='Waktu: %{x:.1f}m<br>Volume: %{y:.1f}L<extra>'+labels[i]+'</extra>'
            ), row=1, col=2)
            
            # Plot 3: Inlet flow
            fig.add_trace(go.Scatter(
                x=sim.time_history,
                y=sim.inlet_flow_history,
                mode='lines',
                name=labels[i],
                line=dict(color=color, width=2),
                showlegend=False,
                hovertemplate='Waktu: %{x:.1f}m<br>Inlet: %{y:.1f}L/m<extra>'+labels[i]+'</extra>'
            ), row=2, col=1)
            
            # Plot 4: Outlet flow
            fig.add_trace(go.Scatter(
                x=sim.time_history,
                y=sim.outlet_flow_history,
                mode='lines',
                name=labels[i],
                line=dict(color=color, width=2),
                showlegend=False,
                hovertemplate='Waktu: %{x:.1f}m<br>Outlet: %{y:.1f}L/m<extra>'+labels[i]+'</extra>'
            ), row=2, col=2)
        
        fig.update_layout(
            height=800,
            showlegend=True,
            hovermode="x unified",
            template="plotly_white"
        )
        
        fig.update_yaxes(title_text="Level (m)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (L)", row=1, col=2)
        fig.update_yaxes(title_text="Inlet (L/m)", row=2, col=1)
        fig.update_yaxes(title_text="Outlet (L/m)", row=2, col=2)
        
        fig.update_xaxes(title_text="Waktu (menit)", row=2, col=1)
        fig.update_xaxes(title_text="Waktu (menit)", row=2, col=2)
        
        return fig

# ====================
# 6. APLIKASI STREAMLIT
# ====================

def create_sidebar():
    """Buat sidebar untuk input parameter"""
    st.sidebar.title("⚙️ Parameter Tangki Air")
    
    st.sidebar.subheader("Dimensi Tangki")
    tank_diameter = st.sidebar.slider("Diameter Tangki (m)", 1.0, 5.0, 2.0, 0.1)
    tank_height = st.sidebar.slider("Tinggi Tangki (m)", 1.0, 10.0, 3.0, 0.1)
    
    st.sidebar.subheader("Parameter Inlet (Pengisian)")
    inlet_flow = st.sidebar.slider("Laju Aliran Inlet (L/menit)", 10.0, 200.0, 50.0, 5.0)
    inlet_pressure = st.sidebar.slider("Tekanan Inlet (kPa)", 50.0, 500.0, 200.0, 10.0)
    
    st.sidebar.subheader("Parameter Outlet (Pengosongan)")
    outlet_diameter = st.sidebar.slider("Diameter Outlet (mm)", 10.0, 100.0, 50.0, 5.0) / 1000
    outlet_height = st.sidebar.slider("Ketinggian Outlet (m)", 0.0, 1.0, 0.1, 0.05)
    
    st.sidebar.subheader("Kondisi Operasi")
    initial_level = st.sidebar.slider("Tingkat Air Awal (m)", 0.0, tank_height, 0.0, 0.1)
    target_level = st.sidebar.slider("Target Tingkat Air (m)", 0.0, tank_height, 
                                    min(2.5, tank_height * 0.9), 0.1)
    
    st.sidebar.subheader("Parameter Simulasi")
    simulation_time = st.sidebar.slider("Waktu Simulasi (menit)", 10, 300, 120, 10)
    
    # Mode operasi
    st.sidebar.subheader("Mode Operasi")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        inlet_active = st.checkbox("Inlet Aktif", value=True)
    with col2:
        outlet_active = st.checkbox("Outlet Aktif", value=False)
    
    # Buat konfigurasi
    config = TankConfig(
        tank_diameter=tank_diameter,
        tank_height=tank_height,
        inlet_flow_rate=inlet_flow,
        inlet_pressure=inlet_pressure,
        outlet_diameter=outlet_diameter,
        outlet_height=outlet_height,
        initial_water_level=initial_level,
        target_water_level=target_level,
        simulation_time=float(simulation_time)
    )
    
    return config, inlet_active, outlet_active

def display_results(simulator, results):
    """Tampilkan hasil simulasi"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Waktu Pengisian",
                 f"{results['time_to_target']:.1f} menit" if results['time_to_target'] else "N/A",
                 delta=None)
        st.metric("Level Maksimum", f"{results['max_level']:.2f} m")
    
    with col2:
        st.metric("Volume Final", f"{results['final_volume']:.0f} L")
        st.metric("Persentase Terisi", f"{results['fill_percentage']:.1f}%")
    
    with col3:
        st.metric("Aliran Inlet Rata-rata",
                 f"{results['avg_inlet_flow']:.1f} L/min")
        st.metric("Aliran Outlet Rata-rata",
                 f"{results['avg_outlet_flow']:.1f} L/min")
    
    with col4:
        st.metric("Total Air Masuk", f"{results['total_water_in']:.0f} L")
        st.metric("Total Air Keluar", f"{results['total_water_out']:.0f} L")

def main():
    """Aplikasi utama Streamlit"""
    st.set_page_config(
        page_title="Simulasi Tangki Air Asrama",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Header
    st.title("💧 Simulasi Sistem Distribusi Air - Tangki Asrama")
    st.markdown("""
    Aplikasi ini mensimulasikan sistem distribusi air di asrama menggunakan model fisika termodinamika.
    Sesuaikan parameter di sidebar untuk melihat bagaimana tangki diisi dan dikosongkan.
    """)
    
    # Sidebar untuk input parameter
    config, inlet_active, outlet_active = create_sidebar()
    
    # Jalankan simulasi
    with st.spinner("Menjalankan simulasi..."):
        simulator = WaterTankSimulator(config, inlet_active, outlet_active)
        results = simulator.run_simulation()
    
    # Tampilkan hasil
    st.success("✅ Simulasi selesai!")
    display_results(simulator, results)
    
    # Tab untuk visualisasi
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📈 Profil Level Air", "📊 Laju Aliran", "📦 Visualisasi Tangki", 
         "🔍 Perbandingan Skenario", "📋 Data & Analisis"]
    )
    
    with tab1:
        st.subheader("Profil Tingkat Air dalam Tangki")
        fig_level = TankVisualization.plot_water_level_profile(simulator)
        st.plotly_chart(fig_level, use_container_width=True)
        
        # Analisis fase
        st.subheader("Analisis Fase Pengoperasian")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if results['time_to_target']:
                st.info(f"⏱️ **Waktu Pengisian ke Target**\n\n{results['time_to_target']:.2f} menit")
        
        with col2:
            if results['time_to_half']:
                st.info(f"⏱️ **Waktu ke Level Setengah**\n\n{results['time_to_half']:.2f} menit")
        
        with col3:
            time_total = simulator.time_history[-1]
            st.info(f"⏱️ **Total Waktu Simulasi**\n\n{time_total:.2f} menit")
    
    with tab2:
        st.subheader("Laju Aliran Inlet dan Outlet")
        fig_flow = TankVisualization.plot_flow_rates(simulator)
        st.plotly_chart(fig_flow, use_container_width=True)
        
        # Keseimbangan air
        st.subheader("Keseimbangan Air")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Total Air Masuk**: {results['total_water_in']:.0f} L")
            st.write(f"**Total Air Keluar**: {results['total_water_out']:.0f} L")
            net_water = results['total_water_in'] - results['total_water_out']
            st.write(f"**Net Air Terserap**: {net_water:.0f} L")
        
        with col2:
            efficiency = (results['final_volume'] / results['total_water_in'] * 100) if results['total_water_in'] > 0 else 0
            st.write(f"**Efisiensi Pengisian**: {min(efficiency, 100):.1f}%")
    
    with tab3:
        st.subheader("Visualisasi Tangki")
        fig_tank = TankVisualization.plot_tank_simulation(simulator)
        st.plotly_chart(fig_tank, use_container_width=True)
    
    with tab4:
        st.subheader("Perbandingan Skenario")
        
        # Create different scenarios
        scenario_options = {
            "Inlet Tinggi": 100.0,
            "Inlet Normal": 50.0,
            "Inlet Rendah": 25.0
        }
        
        selected_scenarios = st.multiselect(
            "Pilih skenario untuk dibandingkan:",
            list(scenario_options.keys()),
            default=["Inlet Normal"]
        )
        
        if len(selected_scenarios) > 1:
            simulators = []
            labels = []
            
            with st.spinner("Menjalankan simulasi perbandingan..."):
                for scenario in selected_scenarios:
                    scenario_config = config.copy()
                    scenario_config.update_parameter("inlet_flow_rate", 
                                                    scenario_options[scenario])
                    
                    scenario_sim = WaterTankSimulator(scenario_config, inlet_active, outlet_active)
                    scenario_sim.run_simulation()
                    
                    simulators.append(scenario_sim)
                    labels.append(f"{scenario} ({scenario_options[scenario]:.0f} L/m)")
            
            fig_comp = TankVisualization.plot_comparison_scenarios(simulators, labels)
            st.plotly_chart(fig_comp, use_container_width=True)
            
            # Comparison table
            st.subheader("Perbandingan Metrik")
            comparison_data = []
            
            for i, scenario in enumerate(selected_scenarios):
                sim = simulators[i]
                comparison_data.append({
                    'Skenario': scenario,
                    'Waktu Pengisian (mnt)': sim.results['time_to_target'] or 0,
                    'Level Maksimum (m)': sim.results['max_level'],
                    'Volume Final (L)': sim.results['final_volume'],
                    'Aliran Inlet Rata-rata (L/m)': sim.results['avg_inlet_flow']
                })
            
            df_comp = pd.DataFrame(comparison_data)
            st.dataframe(df_comp.style.format({
                'Waktu Pengisian (mnt)': '{:.2f}',
                'Level Maksimum (m)': '{:.2f}',
                'Volume Final (L)': '{:.0f}',
                'Aliran Inlet Rata-rata (L/m)': '{:.1f}'
            }), use_container_width=True)
    
    with tab5:
        st.subheader("Data Simulasi")
        
        # Buat dataframe
        data = {
            'Waktu (menit)': simulator.time_history,
            'Level Air (m)': simulator.level_history,
            'Volume (L)': simulator.volume_history,
            'Inlet Flow (L/min)': simulator.inlet_flow_history,
            'Outlet Flow (L/min)': simulator.outlet_flow_history
        }
        
        df = pd.DataFrame(data)
        
        # Tampilkan tabel
        st.dataframe(df.style.format({
            'Waktu (menit)': '{:.1f}',
            'Level Air (m)': '{:.3f}',
            'Volume (L)': '{:.1f}',
            'Inlet Flow (L/min)': '{:.2f}',
            'Outlet Flow (L/min)': '{:.2f}'
        }), use_container_width=True, height=400)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Data sebagai CSV",
            data=csv,
            file_name="simulasi_tangki_air.csv",
            mime="text/csv"
        )
        
        # Analisis statistik
        st.subheader("Statistik Simulasi")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Statistik Level Air**")
            st.write(f"- Level Awal: {config.initial_water_level:.3f} m")
            st.write(f"- Level Maksimum: {results['max_level']:.3f} m")
            st.write(f"- Level Akhir: {results['final_level']:.3f} m")
            st.write(f"- Range: {results['max_level'] - results['min_level']:.3f} m")
        
        with col2:
            st.write("**Statistik Aliran**")
            st.write(f"- Aliran Inlet Rata-rata: {results['avg_inlet_flow']:.2f} L/min")
            st.write(f"- Aliran Outlet Rata-rata: {results['avg_outlet_flow']:.2f} L/min")
            st.write(f"- Total Air Masuk: {results['total_water_in']:.0f} L")
            st.write(f"- Total Air Keluar: {results['total_water_out']:.0f} L")
        
        # Parameter simulasi
        with st.expander("📋 Parameter Simulasi Lengkap"):
            param_dict = {
                "Diameter Tangki": f"{config.tank_diameter} m",
                "Tinggi Tangki": f"{config.tank_height} m",
                "Radius Tangki": f"{config.tank_radius:.2f} m",
                "Luas Penampang": f"{config.tank_cross_section:.2f} m²",
                "Volume Tangki": f"{config.tank_volume * 1000:.0f} L",
                "Laju Inlet": f"{config.inlet_flow_rate} L/menit",
                "Diameter Outlet": f"{config.outlet_diameter * 1000:.1f} mm",
                "Ketinggian Outlet": f"{config.outlet_height} m",
                "Level Awal": f"{config.initial_water_level} m",
                "Target Level": f"{config.target_water_level} m",
                "Waktu Simulasi": f"{config.simulation_time} menit"
            }
            
            for param, value in param_dict.items():
                st.write(f"**{param}**: {value}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    ### 📚 Persamaan Fisika yang Digunakan
    
    **Hukum Torricelli untuk Outlet Flow:**
    $$Q_{out} = C_d \\cdot A \\cdot \\sqrt{2gh}$$
    
    Dimana:
    - $Q_{out}$ = Laju aliran outlet (m³/s)
    - $C_d$ = Koefisien discharge (~0.6)
    - $A$ = Area outlet (m²)
    - $g$ = Gravitasi (9.81 m/s²)
    - $h$ = Tinggi air di atas outlet (m)
    
    **Persamaan Diferensial:**
    $$\\frac{dh}{dt} = \\frac{Q_{in} - Q_{out}}{A_{tank}}$$
    """)

if __name__ == "__main__":
    main()