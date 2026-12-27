"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Search,
  MapPin,
  ParkingSquare,
  CarFront,
  CircleParking,
  SlidersHorizontal,
  Clock3,
  Building2,
  Activity,
} from "lucide-react";

import Sidebar from "@/components/Sidebar";
import Header from "@/components/Header";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8001"
).replace(/\/+$/, "");

type Slot = {
  slot_id: string;
  status: "AVAILABLE" | "OCCUPIED" | "UNKNOWN" | string;
  confidence: number | null;
};

type Health = {
  pipeline_status: string;
  camera_status: string;
  ready: boolean;
  frame_ready: boolean;
  error: string | null;
};

type ParkingData = {
  timestamp: string | null;
  total_slots: number;
  available_slots: number;
  occupied_slots: number;
  unknown_slots: number;
  slots: Slot[];
  status_source?: string;
};

type Filter = "All" | "Available" | "Occupied" | "Unknown";

function getCounts(slots: Slot[]) {
  return {
    total_slots: slots.length,
    available_slots: slots.filter((slot) => slot.status === "AVAILABLE").length,
    occupied_slots: slots.filter((slot) => slot.status === "OCCUPIED").length,
    unknown_slots: slots.filter((slot) => slot.status === "UNKNOWN").length,
  };
}

export default function ParkingLotsPage() {
  const [parking, setParking] = useState<ParkingData | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const [health, setHealth] = useState<Health | null>(null);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<Filter>("All");
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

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

      let data: ParkingData;

      if (statusResponse.ok) {
        const responseData = await statusResponse.json();
        const slots: Slot[] = responseData.slots ?? [];
        const counts = getCounts(slots);
        const summary = responseData.summary ?? {};

        data = {
          timestamp: responseData.timestamp ?? null,
          total_slots: summary.total_slots ?? counts.total_slots,
          available_slots: summary.available_slots ?? counts.available_slots,
          occupied_slots: summary.occupied_slots ?? counts.occupied_slots,
          unknown_slots: summary.unknown_slots ?? counts.unknown_slots,
          slots,
          status_source: responseData.status_source,
        };
      } else {
        // Fallback endpoint
        const fallbackResponse = await fetch(`${API_URL}/api/parking/slots`, {
          cache: "no-store",
          signal,
        });

        if (!fallbackResponse.ok) {
          throw new Error("Parking data unavailable");
        }

        const fallbackData = await fallbackResponse.json();
        const slots: Slot[] = fallbackData.slots ?? [];

        data = {
          ...getCounts(slots),
          timestamp: fallbackData.timestamp ?? null,
          slots,
        };
      }

      if (signal.aborted) return;

      setHealth(healthData);
      setParking(data);
      setLastUpdated(data.timestamp ?? new Date().toISOString());
      setError(null);
    } catch (err) {
      if (signal.aborted) return;

      console.error("Parking Lots update failed:", err);

      setHealth(null);
      setError(err instanceof Error ? err.message : "Connection failed");
    } finally {
      if (!signal.aborted) {
        setLoading(false);
      }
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
  }, [loadData, refreshKey]);

  const operational = health?.pipeline_status === "running";
  // const cameraOnline = health?.camera_status === "connected";

  const filteredSlots = useMemo(() => {
    const query = search.trim().toLowerCase();

    return (parking?.slots ?? []).filter((slot) => {
      const matchesSearch = slot.slot_id.toLowerCase().includes(query);

      const matchesFilter =
        filter === "All" || slot.status === filter.toUpperCase();

      return matchesSearch && matchesFilter;
    });
  }, [parking, search, filter]);

  const utilization =
    parking && parking.total_slots > 0
      ? Math.round((parking.occupied_slots / parking.total_slots) * 100)
      : 0;

  const stats = [
    {
      title: "Total Parking Slots",
      value: parking?.total_slots ?? "—",
      icon: ParkingSquare,
      color: "blue",
    },
    {
      title: "Available",
      value: parking?.available_slots ?? "—",
      icon: CircleParking,
      color: "green",
    },
    {
      title: "Occupied",
      value: parking?.occupied_slots ?? "—",
      icon: CarFront,
      color: "orange",
    },
    {
      title: "Unknown",
      value: parking?.unknown_slots ?? "—",
      icon: Activity,
      color: "purple",
    },
  ];

  return (
    <div className="dashboard-shell">
      <Sidebar />

      <main className="dashboard-main">
        <Header />

        <div className="dashboard-content parking-lots-page">
          <section className="parking-lots-heading">
            <div>
              <div className="page-eyebrow">
                <Building2 size={15} />
                PARKING MANAGEMENT
              </div>

              <h2>Parking Lots</h2>

              <p>
                Monitor your AI-powered parking infrastructure in real time.
              </p>
            </div>

            <span
              className={`parking-lot-status ${
                operational ? "operational" : "maintenance"
              }`}
            >
              <span />
              {operational ? "Operational" : "Offline"}
            </span>
          </section>

          {error && (
            <div className="parking-empty-state">
              <Activity size={25} />
              <strong>Backend connection unavailable</strong>
              <span>{error}</span>
              <button
                type="button"
                onClick={() => {
                  setError(null);
                  setLoading(true);
                  setRefreshKey((value) => value + 1);
                }}
              >
                Retry connection
              </button>
            </div>
          )}

          <section className="parking-lot-stats">
            {stats.map(({ title, value, icon: Icon, color }) => (
              <article className="parking-lot-stat" key={title}>
                <div className={`parking-lot-stat-icon ${color}`}>
                  <Icon size={21} />
                </div>

                <div>
                  <span>{title}</span>
                  <strong>{value}</strong>
                </div>
              </article>
            ))}
          </section>

          <section className="parking-lots-results">
            <div className="parking-lots-results-heading">
              <div>
                <h3>Connected Parking Location</h3>
                <p>
                  {parking
                    ? `${parking.total_slots} AI-configured parking spaces`
                    : "Waiting for live parking data"}
                </p>
              </div>

              <span className="demo-source-note">
                <span />
                LIVE API
              </span>
            </div>

            <article className="parking-lot-card">
              <div className="parking-lot-card-top">
                <div className="parking-lot-icon">
                  <ParkingSquare size={23} />
                </div>

                <span
                  className={`parking-lot-status ${
                    operational ? "operational" : "maintenance"
                  }`}
                >
                  <span />
                  {operational ? "Operational" : "Maintenance"}
                </span>
              </div>

              <div className="parking-lot-title">
                <h3>AI Connected Parking Area</h3>
                <p>
                  <MapPin size={14} />
                  Configured camera location
                </p>
              </div>

              <div className="parking-lot-capacity">
                <div>
                  <span>Parking capacity</span>
                  <strong>{parking?.total_slots ?? "—"} spaces</strong>
                </div>

                <span className="demo-label small">LIVE</span>
              </div>

              <div className="parking-lot-progress">
                <div className="parking-lot-progress-track">
                  <span style={{ width: `${utilization}%` }} />
                </div>

                <span>{utilization}% occupied</span>
              </div>

              <div className="parking-lot-card-stats">
                <div>
                  <span className="legend-dot occupied" />
                  <span>Occupied</span>
                  <strong>{parking?.occupied_slots ?? "—"}</strong>
                </div>

                <div>
                  <span className="legend-dot available" />
                  <span>Available</span>
                  <strong>{parking?.available_slots ?? "—"}</strong>
                </div>
              </div>

              <div className="parking-lot-details">
                <div>
                  <span>AI Pipeline</span>
                  <strong>{health?.pipeline_status ?? "Checking"}</strong>
                </div>

                <div>
                  <span>Camera</span>
                  <strong>{health?.camera_status ?? "Checking"}</strong>
                </div>

                <div>
                  <span>Data source</span>
                  <strong>{parking?.status_source ?? "Live API"}</strong>
                </div>
              </div>

              <div className="parking-lot-card-footer">
                <span>
                  <Clock3 size={13} />
                  {lastUpdated
                    ? new Date(lastUpdated).toLocaleTimeString()
                    : "Waiting for update"}
                </span>

                <span>
                  <Activity size={14} />
                  Auto refresh: 2.5s
                </span>
              </div>
            </article>
          </section>

          <section className="parking-lots-results">
            <div className="parking-lots-results-heading">
              <div>
                <h3>Individual Parking Slots</h3>
                <p>
                  {filteredSlots.length} of {parking?.total_slots ?? 0} slots
                </p>
              </div>
            </div>

            <div className="parking-lots-toolbar">
              <div className="parking-lots-search">
                <Search size={18} />
                <input
                  type="search"
                  placeholder="Search slot ID..."
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  aria-label="Search parking slots"
                />
              </div>

              <div className="parking-lots-filters">
                <SlidersHorizontal size={17} />

                {(["All", "Available", "Occupied", "Unknown"] as Filter[]).map(
                  (item) => (
                    <button
                      key={item}
                      type="button"
                      className={`parking-filter${
                        filter === item ? " active" : ""
                      }`}
                      onClick={() => setFilter(item)}
                      aria-pressed={filter === item}
                    >
                      {item}
                    </button>
                  ),
                )}
              </div>
            </div>

            {loading && !parking ? (
              <div className="parking-empty-state">
                <Activity size={28} />
                <strong>Connecting to AI pipeline</strong>
                <span>Loading parking slot information...</span>
              </div>
            ) : filteredSlots.length === 0 ? (
              <div className="parking-lots-empty">
                <Search size={28} />
                <strong>No parking slots found</strong>
                <span>Try another search or filter.</span>
                <button
                  type="button"
                  onClick={() => {
                    setSearch("");
                    setFilter("All");
                  }}
                >
                  Clear filters
                </button>
              </div>
            ) : (
              <div className="parking-slots-grid">
                {filteredSlots.map((slot) => (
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
            )}
          </section>

          <footer className="dashboard-footer">
            <span>SmartParking AI</span>
            <span>Real-time AI parking management</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
