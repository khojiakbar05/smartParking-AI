"use client";

import { useCallback, useEffect, useState } from "react";
import {
  CarFront,
  ParkingSquare,
  CircleParking,
  Activity,
  Clock3,
  Video,
  Cpu,
} from "lucide-react";
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip } from "recharts";

import Sidebar from "@/components/Sidebar";
import Header from "@/components/Header";
import LiveCamera from "@/components/LiveCamera";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8001"
).replace(/\/+$/, "");

type Slot = {
  slot_id: string;
  status: "AVAILABLE" | "OCCUPIED" | "UNKNOWN" | string;
  confidence: number | null;
};

type ParkingData = {
  timestamp: string | null;
  pipeline_status: string;
  total_slots: number;
  available_slots: number;
  occupied_slots: number;
  unknown_slots: number;
  vehicle_count: number;
  slots: Slot[];
  status_source?: string;
};

type Health = {
  pipeline_status: string;
  camera_status: string;
  ready: boolean;
  frame_ready: boolean;
  error: string | null;
};

const COLORS = ["#22c55e", "#f97316", "#64748b"];

function countSlots(slots: Slot[]) {
  return {
    total_slots: slots.length,
    available_slots: slots.filter((s) => s.status === "AVAILABLE").length,
    occupied_slots: slots.filter((s) => s.status === "OCCUPIED").length,
    unknown_slots: slots.filter((s) => s.status === "UNKNOWN").length,
  };
}

export default function DashboardPage() {
  const [parking, setParking] = useState<ParkingData | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [connected, setConnected] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);

  const loadData = useCallback(async (signal: AbortSignal) => {
    try {
      const [healthResponse, statusResponse] = await Promise.all([
        fetch(`${API_URL}/api/health`, {
          cache: "no-store",
          signal,
        }),
        fetch(`${API_URL}/api/parking/status`, {
          cache: "no-store",
          signal,
        }),
      ]);

      if (!healthResponse.ok) {
        throw new Error("Backend health check failed");
      }

      const healthData: Health = await healthResponse.json();

      if (signal.aborted) return;

      setHealth(healthData);
      setConnected(healthData.pipeline_status === "running");

      if (statusResponse.ok) {
        const data = await statusResponse.json();
        const summary = data.summary ?? {};
        const slots: Slot[] = data.slots ?? [];
        const counts = countSlots(slots);

        if (signal.aborted) return;

        setParking({
          timestamp: data.timestamp ?? null,
          pipeline_status: healthData.pipeline_status,
          total_slots: summary.total_slots ?? counts.total_slots,
          available_slots: summary.available_slots ?? counts.available_slots,
          occupied_slots: summary.occupied_slots ?? counts.occupied_slots,
          unknown_slots: summary.unknown_slots ?? counts.unknown_slots,
          vehicle_count: summary.vehicle_count ?? 0,
          slots,
          status_source: data.status_source,
        });

        setLastUpdated(data.timestamp ?? new Date().toISOString());
        return;
      }

      // Fallback endpoint
      const slotsResponse = await fetch(`${API_URL}/api/parking/slots`, {
        cache: "no-store",
        signal,
      });

      if (!slotsResponse.ok) {
        throw new Error("Parking data is unavailable");
      }

      const slotsData = await slotsResponse.json();
      const slots: Slot[] = slotsData.slots ?? [];
      const counts = countSlots(slots);

      if (signal.aborted) return;

      setParking({
        ...counts,
        timestamp: slotsData.timestamp ?? null,
        pipeline_status:
          slotsData.pipeline_status ?? healthData.pipeline_status,
        vehicle_count: 0,
        slots,
      });

      setLastUpdated(slotsData.timestamp ?? new Date().toISOString());
    } catch (error) {
      if (signal.aborted) return;

      console.error("Dashboard update failed:", error);
      setHealth(null);
      setConnected(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    let timeoutId: number | undefined;
    let controller: AbortController | null = null;

    const poll = async () => {
      if (!active) return;

      controller = new AbortController();

      await loadData(controller.signal);

      if (active) {
        timeoutId = window.setTimeout(() => {
          void poll();
        }, 2500);
      }
    };

    void poll();

    return () => {
      active = false;

      if (timeoutId !== undefined) {
        window.clearTimeout(timeoutId);
      }

      controller?.abort();
    };
  }, [loadData]);

  const stats = [
    {
      title: "Total Parking Slots",
      value: parking?.total_slots ?? "—",
      detail: "AI-configured parking spaces",
      icon: ParkingSquare,
      color: "blue",
    },
    {
      title: "Available Slots",
      value: parking?.available_slots ?? "—",
      detail: "Currently available",
      icon: CircleParking,
      color: "green",
    },
    {
      title: "Occupied Slots",
      value: parking?.occupied_slots ?? "—",
      detail: "Currently occupied",
      icon: CarFront,
      color: "orange",
    },
    {
      title: "Detected Vehicles",
      value: parking?.vehicle_count ?? "—",
      detail: "Latest AI pipeline snapshot",
      icon: Activity,
      color: "purple",
    },
  ];

  const distribution = [
    { name: "Available", value: parking?.available_slots ?? 0 },
    { name: "Occupied", value: parking?.occupied_slots ?? 0 },
    { name: "Unknown", value: parking?.unknown_slots ?? 0 },
  ];

  const pipelineOnline = health?.pipeline_status === "running";
  const cameraOnline = health?.camera_status === "connected";
  const hasData = parking !== null;

  return (
    <div className="dashboard-shell">
      <Sidebar />

      <main className="dashboard-main">
        <Header />

        <div className="dashboard-content">
          <section className="welcome-section">
            <div>
              <h2>Parking Dashboard</h2>
              <p>
                Monitor your parking infrastructure and AI detection system in
                real time.
              </p>
            </div>

            <div className="connection-status">
              <span className={`status-pulse ${connected ? "" : "offline"}`} />
              <span>
                {connected
                  ? "AI Pipeline Connected"
                  : "Connecting to system..."}
              </span>
            </div>
          </section>

          <section className="stats-grid">
            {stats.map(({ title, value, detail, icon: Icon, color }) => (
              <article className="stat-card" key={title}>
                <div className="stat-card-top">
                  <div className={`stat-icon ${color}`}>
                    <Icon size={21} />
                  </div>
                </div>
                <div className="stat-value">{value}</div>
                <div className="stat-title">{title}</div>
                <div className="stat-detail">{detail}</div>
              </article>
            ))}
          </section>

          <section className="camera-section" aria-label="Live parking camera">
            <LiveCamera />
          </section>

          <section className="dashboard-grid">
            <article className="panel parking-panel">
              <div className="panel-heading">
                <div>
                  <h3>Parking Overview</h3>
                  <p>Live status of individual parking slots</p>
                </div>
                <span className="panel-tag">LIVE</span>
              </div>

              {hasData ? (
                <div className="parking-slots-grid">
                  {parking.slots.map((slot) => (
                    <div
                      className={`parking-slot ${slot.status.toLowerCase()}`}
                      key={slot.slot_id}
                      title={`${slot.slot_id} · ${slot.status} · Confidence: ${
                        slot.confidence == null
                          ? "N/A"
                          : `${(slot.confidence * 100).toFixed(1)}%`
                      }`}
                    >
                      <CarFront size={20} />
                      <strong>{slot.slot_id}</strong>
                      <span>{slot.status}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="parking-empty-state">
                  <div className="empty-icon">
                    <ParkingSquare size={27} />
                  </div>
                  <strong>Waiting for parking data</strong>
                  <span>Connecting to the AI parking pipeline.</span>
                </div>
              )}

              <div className="parking-legend">
                <span>
                  <i className="legend-dot available" /> Available
                </span>
                <span>
                  <i className="legend-dot occupied" /> Occupied
                </span>
                <span>
                  <i className="legend-dot unknown" /> Unknown
                </span>
              </div>
            </article>

            <article className="panel analytics-panel">
              <div className="panel-heading">
                <div>
                  <h3>Parking Distribution</h3>
                  <p>Current AI slot status breakdown</p>
                </div>
              </div>

              {hasData ? (
                <>
                  <div style={{ width: "100%", height: 230 }}>
                    <ResponsiveContainer>
                      <PieChart>
                        <Pie
                          data={distribution}
                          dataKey="value"
                          nameKey="name"
                          cx="50%"
                          cy="50%"
                          innerRadius={58}
                          outerRadius={88}
                          paddingAngle={3}
                        >
                          {distribution.map((entry, index) => (
                            <Cell key={entry.name} fill={COLORS[index]} />
                          ))}
                        </Pie>
                        <Tooltip />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="distribution-values">
                    {distribution.map((item, index) => (
                      <div key={item.name}>
                        <i
                          className="legend-dot"
                          style={{ background: COLORS[index] }}
                        />
                        <span>{item.name}</span>
                        <strong>{item.value}</strong>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <div className="analytics-empty-state">
                  <div className="empty-chart">
                    <Activity size={27} />
                  </div>
                  <strong>No snapshot available</strong>
                  <span>Waiting for live parking data.</span>
                </div>
              )}
            </article>
          </section>

          <section className="dashboard-grid bottom-grid">
            <article className="panel activity-panel">
              <div className="panel-heading">
                <div>
                  <h3>Latest Update</h3>
                  <p>Most recent AI pipeline snapshot</p>
                </div>
                <Clock3 size={19} className="muted-icon" />
              </div>
              <div className="activity-empty">
                {lastUpdated
                  ? new Date(lastUpdated).toLocaleString()
                  : "Waiting for the first update..."}
              </div>
              {parking?.status_source && (
                <div className="activity-empty">
                  Data source: {parking.status_source}
                </div>
              )}
            </article>

            <article className="panel health-panel">
              <div className="panel-heading">
                <div>
                  <h3>System Health</h3>
                  <p>Infrastructure status</p>
                </div>
                <span
                  className={
                    pipelineOnline ? "health-waiting" : "health-waiting"
                  }
                >
                  {pipelineOnline ? "Operational" : "Checking"}
                </span>
              </div>

              <div className="health-item">
                <div className="health-item-icon">
                  <Cpu size={18} />
                </div>
                <div className="health-item-copy">
                  <strong>AI Pipeline</strong>
                  <span>{health?.pipeline_status ?? "Connecting"}</span>
                </div>
                <span
                  className={`health-indicator ${pipelineOnline ? "online" : "pending"}`}
                />
              </div>

              <div className="health-item">
                <div className="health-item-icon">
                  <Video size={18} />
                </div>
                <div className="health-item-copy">
                  <strong>Camera</strong>
                  <span>{health?.camera_status ?? "Connecting"}</span>
                </div>
                <span
                  className={`health-indicator ${cameraOnline ? "online" : "pending"}`}
                />
              </div>

              <div className="health-item">
                <div className="health-item-icon">
                  <Activity size={18} />
                </div>
                <div className="health-item-copy">
                  <strong>Backend API</strong>
                  <span>{health ? "Connected" : "Unavailable"}</span>
                </div>
                <span
                  className={`health-indicator ${health ? "online" : "pending"}`}
                />
              </div>
            </article>
          </section>

          <footer className="dashboard-footer">
            <span>SmartParking AI</span>
            <span>Real-time intelligent parking management</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
