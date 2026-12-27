"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  CarFront,
  CircleParking,
  Clock3,
  ParkingSquare,
  RefreshCw,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import Sidebar from "@/components/Sidebar";
import Header from "@/components/Header";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8001"
).replace(/\/+$/, "");

const COLORS = ["#22c55e", "#f97316", "#64748b"];

type Slot = {
  slot_id: string;
  status: string;
  confidence: number | null;
};

type ParkingData = {
  timestamp: string | null;
  total_slots: number;
  available_slots: number;
  occupied_slots: number;
  unknown_slots: number;
  vehicle_count: number;
  slots: Slot[];
  status_source?: string;
};

function buildParkingData(data: Record<string, unknown>): ParkingData {
  const slots = (Array.isArray(data.slots) ? data.slots : []) as Slot[];
  const summary = (data.summary ?? {}) as Record<string, number | undefined>;

  const available = slots.filter((slot) => slot.status === "AVAILABLE").length;
  const occupied = slots.filter((slot) => slot.status === "OCCUPIED").length;
  const unknown = slots.filter((slot) => slot.status === "UNKNOWN").length;

  return {
    timestamp: (data.timestamp as string | null) ?? null,
    total_slots: summary.total_slots ?? slots.length,
    available_slots: summary.available_slots ?? available,
    occupied_slots: summary.occupied_slots ?? occupied,
    unknown_slots: summary.unknown_slots ?? unknown,
    vehicle_count: summary.vehicle_count ?? 0,
    slots,
    status_source: data.status_source as string | undefined,
  };
}

export default function AnalyticsPage() {
  const [parking, setParking] = useState<ParkingData | null>(null);
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let active = true;
    let timeoutId: number | undefined;
    let controller: AbortController | null = null;

    const poll = async () => {
      if (!active) return;

      controller = new AbortController();

      try {
        let response = await fetch(`${API_URL}/api/parking/status`, {
          cache: "no-store",
          signal: controller.signal,
        });

        if (!response.ok) {
          response = await fetch(`${API_URL}/api/parking/slots`, {
            cache: "no-store",
            signal: controller.signal,
          });
        }

        if (!response.ok) {
          throw new Error(`Parking data request failed: ${response.status}`);
        }

        const rawData = (await response.json()) as Record<string, unknown>;
        const nextData = buildParkingData(rawData);

        if (!active) return;

        setParking(nextData);
        setLastUpdated(nextData.timestamp ?? new Date().toISOString());
        setError(null);
      } catch (err) {
        if (!active || controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : "Could not load analytics");
      } finally {
        if (active) {
          timeoutId = window.setTimeout(() => void poll(), 2500);
        }
      }
    };

    void poll();

    return () => {
      active = false;
      if (timeoutId !== undefined) window.clearTimeout(timeoutId);
      controller?.abort();
    };
  }, [refreshKey]);

  const distribution = useMemo(
    () => [
      { name: "Available", value: parking?.available_slots ?? 0 },
      { name: "Occupied", value: parking?.occupied_slots ?? 0 },
      { name: "Unknown", value: parking?.unknown_slots ?? 0 },
    ],
    [parking],
  );

  const utilization =
    parking && parking.total_slots > 0
      ? Math.round((parking.occupied_slots / parking.total_slots) * 100)
      : 0;

  const confidenceData = useMemo(
    () =>
      (parking?.slots ?? []).map((slot) => ({
        slot: slot.slot_id,
        confidence:
          slot.confidence == null
            ? 0
            : Number((slot.confidence * 100).toFixed(1)),
      })),
    [parking],
  );

  const knownSlots =
    (parking?.available_slots ?? 0) + (parking?.occupied_slots ?? 0);

  const stats = [
    {
      label: "Total parking slots",
      value: parking?.total_slots ?? "—",
      detail: "Configured parking spaces",
      icon: ParkingSquare,
      color: "blue",
    },
    {
      label: "Available spaces",
      value: parking?.available_slots ?? "—",
      detail: "Currently vacant",
      icon: CircleParking,
      color: "green",
    },
    {
      label: "Occupied spaces",
      value: parking?.occupied_slots ?? "—",
      detail: "Currently occupied",
      icon: CarFront,
      color: "orange",
    },
    {
      label: "Detected vehicles",
      value: parking?.vehicle_count ?? "—",
      detail: "Latest inference snapshot",
      icon: Activity,
      color: "purple",
    },
  ];

  return (
    <div className="dashboard-shell">
      <Sidebar />

      <main className="dashboard-main">
        <Header />

        <div className="dashboard-content monitoring-page">
          <section className="monitoring-heading">
            <div>
              <div className="page-eyebrow">
                <TrendingUp size={15} />
                PARKING INSIGHTS
              </div>
              <h2>Analytics</h2>
              <p>
                Real-time parking occupancy and AI detection statistics.
              </p>
            </div>

            <button
              type="button"
              className="monitoring-refresh-button"
              onClick={() => setRefreshKey((value) => value + 1)}
            >
              <RefreshCw size={15} />
              Refresh data
            </button>
          </section>

          {error && (
            <div className="monitoring-error">
              <Activity size={18} />
              <span>{error}</span>
            </div>
          )}

          <section className="stats-grid analytics-stats-grid">
            {stats.map(({ label, value, detail, icon: Icon, color }) => (
              <article className="stat-card" key={label}>
                <div className="stat-card-top">
                  <div className={`stat-icon ${color}`}>
                    <Icon size={21} />
                  </div>
                </div>
                <div className="stat-value">{value}</div>
                <div className="stat-title">{label}</div>
                <div className="stat-detail">{detail}</div>
              </article>
            ))}
          </section>

          <section className="analytics-overview-grid">
            <article className="panel analytics-chart-panel">
              <div className="panel-heading">
                <div>
                  <h3>Parking occupancy</h3>
                  <p>Current distribution of configured parking slots</p>
                </div>
                <span className="monitoring-live-label">
                  <span />
                  LIVE
                </span>
              </div>

              {parking ? (
                <>
                  <div className="analytics-donut-wrap">
                    <div className="analytics-donut">
                      <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                          <Pie
                            data={distribution}
                            dataKey="value"
                            nameKey="name"
                            cx="50%"
                            cy="50%"
                            innerRadius={66}
                            outerRadius={94}
                            paddingAngle={3}
                            stroke="none"
                          >
                            {distribution.map((entry, index) => (
                              <Cell key={entry.name} fill={COLORS[index]} />
                            ))}
                          </Pie>
                          <Tooltip />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="analytics-donut-center">
                      <strong>{utilization}%</strong>
                      <span>Occupied</span>
                    </div>
                  </div>

                  <div className="analytics-legend">
                    {distribution.map((item, index) => (
                      <div key={item.name}>
                        <span>
                          <i style={{ background: COLORS[index] }} />
                          {item.name}
                        </span>
                        <strong>{item.value}</strong>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <div className="analytics-empty-state">
                  <div className="empty-chart"><Activity size={27} /></div>
                  <strong>Waiting for parking data</strong>
                  <span>Analytics will appear after the first AI snapshot.</span>
                </div>
              )}
            </article>

            <article className="panel utilization-panel">
              <div className="panel-heading">
                <div>
                  <h3>Utilization rate</h3>
                  <p>Occupied spaces compared with total capacity</p>
                </div>
                <TrendingUp size={19} className="muted-icon" />
              </div>

              <div className="utilization-number">
                <strong>{parking ? `${utilization}%` : "—"}</strong>
                <span>Current occupancy</span>
              </div>

              <div
                className="utilization-track"
                role="progressbar"
                aria-label="Parking occupancy"
                aria-valuenow={utilization}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <span style={{ width: `${utilization}%` }} />
              </div>

              <div className="utilization-breakdown">
                <div>
                  <span>Occupied</span>
                  <strong>{parking?.occupied_slots ?? "—"}</strong>
                </div>
                <div>
                  <span>Available</span>
                  <strong>{parking?.available_slots ?? "—"}</strong>
                </div>
                <div>
                  <span>Unknown</span>
                  <strong>{parking?.unknown_slots ?? "—"}</strong>
                </div>
              </div>

              <div className="utilization-note">
                {knownSlots} of {parking?.total_slots ?? 0} spaces have a known
                occupancy state.
              </div>
            </article>
          </section>

          <section className="panel analytics-confidence-panel">
            <div className="panel-heading">
              <div>
                <h3>Slot detection confidence</h3>
                <p>
                  Model confidence for each parking slot in the latest snapshot
                </p>
              </div>
              <span className="analytics-unit-label">CONFIDENCE %</span>
            </div>

            {confidenceData.length > 0 ? (
              <div className="analytics-bar-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={confidenceData}
                    margin={{ top: 12, right: 12, left: -18, bottom: 5 }}
                  >
                    <CartesianGrid stroke="#26344b" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="slot"
                      tick={{ fill: "#91a0b8", fontSize: 11 }}
                      axisLine={{ stroke: "#34445c" }}
                      tickLine={false}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fill: "#91a0b8", fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "#111c2e",
                        border: "1px solid #34445c",
                        borderRadius: 8,
                        color: "#edf2ff",
                      }}
                      formatter={(value) => [`${value}%`, "Confidence"]}
                    />
                    <Bar
                      dataKey="confidence"
                      fill="#7c8cff"
                      radius={[5, 5, 0, 0]}
                      maxBarSize={42}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="analytics-empty-state">
                <div className="empty-chart"><Activity size={27} /></div>
                <strong>No confidence data</strong>
                <span>Waiting for the first parking snapshot.</span>
              </div>
            )}

            <p className="analytics-chart-footnote">
              Slots with no confidence value are displayed as 0% in this chart;
              this does not mean the model predicted an empty slot.
            </p>
          </section>

          <section className="panel analytics-update-panel">
            <div className="analytics-update-icon">
              <Clock3 size={19} />
            </div>
            <div>
              <strong>Latest data update</strong>
              <span>
                {lastUpdated
                  ? new Date(lastUpdated).toLocaleString()
                  : "Waiting for the first update"}
              </span>
            </div>
            <div className="analytics-update-source">
              Source: {parking?.status_source ?? "Parking API"}
            </div>
          </section>

          <footer className="dashboard-footer">
            <span>SmartParking AI</span>
            <span>Live parking analytics · Auto refresh: 2.5s</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
