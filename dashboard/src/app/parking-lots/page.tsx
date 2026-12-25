
"use client";

import { useMemo, useState } from "react";
import {
  Search,
  MapPin,
  ParkingSquare,
  CarFront,
  CircleParking,
  ArrowUpRight,
  SlidersHorizontal,
  Clock3,
  Building2,
} from "lucide-react";
import Sidebar from "@/components/Sidebar";
import Header from "@/components/Header";

type ParkingLot = {
  id: number;
  name: string;
  address: string;
  city: string;
  capacity: number;
  occupied: number;
  available: number;
  status: "Operational" | "Maintenance";
  updated: string;
};

const demoLots: ParkingLot[] = [
  {
    id: 1,
    name: "Seoul Central Parking",
    address: "Jung-gu, Seoul",
    city: "Seoul",
    capacity: 120,
    occupied: 84,
    available: 36,
    status: "Operational",
    updated: "Demo data",
  },
  {
    id: 2,
    name: "Gangnam Smart Parking",
    address: "Gangnam-gu, Seoul",
    city: "Seoul",
    capacity: 80,
    occupied: 52,
    available: 28,
    status: "Operational",
    updated: "Demo data",
  },
  {
    id: 3,
    name: "Gwangju University Parking",
    address: "Nam-gu, Gwangju",
    city: "Gwangju",
    capacity: 60,
    occupied: 0,
    available: 0,
    status: "Maintenance",
    updated: "Demo data",
  },
];

type Filter = "All" | "Operational" | "Maintenance";

export default function ParkingLotsPage() {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<Filter>("All");
  const [selectedLot, setSelectedLot] = useState<number | null>(null);

  const filteredLots = useMemo(() => {
    const query = search.trim().toLowerCase();

    return demoLots.filter((lot) => {
      const matchesSearch =
        !query ||
        lot.name.toLowerCase().includes(query) ||
        lot.address.toLowerCase().includes(query) ||
        lot.city.toLowerCase().includes(query);

      const matchesFilter =
        filter === "All" || lot.status === filter;

      return matchesSearch && matchesFilter;
    });
  }, [search, filter]);

  const totalCapacity = demoLots.reduce(
    (sum, lot) => sum + lot.capacity,
    0,
  );

  const operationalCount = demoLots.filter(
    (lot) => lot.status === "Operational",
  ).length;

  const totalOccupied = demoLots.reduce(
    (sum, lot) => sum + lot.occupied,
    0,
  );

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
                Explore and monitor your registered parking locations.
              </p>
            </div>

            <span className="demo-label">
              DEMO DATA
            </span>
          </section>

          <section className="parking-lot-stats">
            <article className="parking-lot-stat">
              <div className="parking-lot-stat-icon blue">
                <ParkingSquare size={21} />
              </div>
              <div>
                <span>Total demo capacity</span>
                <strong>{totalCapacity}</strong>
              </div>
            </article>

            <article className="parking-lot-stat">
              <div className="parking-lot-stat-icon green">
                <CircleParking size={21} />
              </div>
              <div>
                <span>Operational locations</span>
                <strong>{operationalCount}</strong>
              </div>
            </article>

            <article className="parking-lot-stat">
              <div className="parking-lot-stat-icon orange">
                <CarFront size={21} />
              </div>
              <div>
                <span>Demo occupied spaces</span>
                <strong>{totalOccupied}</strong>
              </div>
            </article>
          </section>

          <section className="parking-lots-toolbar">
            <div className="parking-lots-search">
              <Search size={18} />
              <input
                type="search"
                placeholder="Search parking locations..."
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                aria-label="Search parking locations"
              />
            </div>

            <div className="parking-lots-filters">
              <SlidersHorizontal size={17} />
              {(["All", "Operational", "Maintenance"] as Filter[]).map(
                (item) => (
                  <button
                    key={item}
                    type="button"
                    className={`parking-filter${filter === item ? " active" : ""}`}
                    onClick={() => setFilter(item)}
                    aria-pressed={filter === item}
                  >
                    {item}
                  </button>
                ),
              )}
            </div>
          </section>

          <section className="parking-lots-results">
            <div className="parking-lots-results-heading">
              <div>
                <h3>Registered Locations</h3>
                <p>
                  {filteredLots.length} of {demoLots.length} demo locations
                </p>
              </div>
              <span className="demo-source-note">
                <span />
                Sample data only
              </span>
            </div>

            {filteredLots.length === 0 ? (
              <div className="parking-lots-empty">
                <Search size={28} />
                <strong>No parking locations found</strong>
                <span>Try another name, city, or status filter.</span>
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
              <div className="parking-lots-grid">
                {filteredLots.map((lot) => {
                  const utilization =
                    lot.capacity > 0
                      ? Math.round((lot.occupied / lot.capacity) * 100)
                      : 0;

                  const isSelected = selectedLot === lot.id;

                  return (
                    <article className="parking-lot-card" key={lot.id}>
                      <div className="parking-lot-card-top">
                        <div className="parking-lot-icon">
                          <ParkingSquare size={23} />
                        </div>
                        <span
                          className={`parking-lot-status ${
                            lot.status === "Operational"
                              ? "operational"
                              : "maintenance"
                          }`}
                        >
                          <span />
                          {lot.status}
                        </span>
                      </div>

                      <div className="parking-lot-title">
                        <h3>{lot.name}</h3>
                        <p>
                          <MapPin size={14} />
                          {lot.address}
                        </p>
                      </div>

                      <div className="parking-lot-capacity">
                        <div>
                          <span>Parking capacity</span>
                          <strong>{lot.capacity} spaces</strong>
                        </div>
                        <span className="demo-label small">DEMO</span>
                      </div>

                      <div className="parking-lot-progress">
                        <div className="parking-lot-progress-track">
                          <span
                            style={{ width: `${utilization}%` }}
                          />
                        </div>
                        <span>{utilization}% occupied</span>
                      </div>

                      <div className="parking-lot-card-stats">
                        <div>
                          <span className="legend-dot occupied" />
                          <span>Occupied</span>
                          <strong>{lot.occupied}</strong>
                        </div>
                        <div>
                          <span className="legend-dot available" />
                          <span>Available</span>
                          <strong>{lot.available}</strong>
                        </div>
                      </div>

                      <div className="parking-lot-card-footer">
                        <span>
                          <Clock3 size={13} />
                          {lot.updated}
                        </span>
                        <button
                          type="button"
                          onClick={() =>
                            setSelectedLot(isSelected ? null : lot.id)
                          }
                          aria-expanded={isSelected}
                        >
                          {isSelected ? "Hide details" : "View details"}
                          <ArrowUpRight size={15} />
                        </button>
                      </div>

                      {isSelected && (
                        <div className="parking-lot-details">
                          <div>
                            <span>Location</span>
                            <strong>{lot.city}, South Korea</strong>
                          </div>
                          <div>
                            <span>Location ID</span>
                            <strong>DEMO-{String(lot.id).padStart(3, "0")}</strong>
                          </div>
                          <div>
                            <span>Data source</span>
                            <strong>Frontend sample data</strong>
                          </div>
                          <p>
                            This location is a UI demonstration. It is not
                            connected to the live AI camera pipeline.
                          </p>
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            )}
          </section>

          <footer className="dashboard-footer">
            <span>SmartParking AI</span>
            <span>Demo parking locations · Not live AI data</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
